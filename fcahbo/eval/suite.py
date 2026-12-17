"""Run every split family of the proposal on its benchmark, then report.

    python -m fcahbo.eval.suite                         # everything, all dops, seed 0
    python -m fcahbo.eval.suite --items job_lehmann sq_hero_random --dops 64
    python -m fcahbo.eval.suite --seeds 0 1 2 3 4       # seeds > first rerun only Bao
    python -m fcahbo.eval.report .tmp/suite             # tables (also run at the end)

Items (benchmark: split families; see fcahbo/io/splits.py):

  job_lehmann             JOB: leave_one_out, random, base_query (Lehmann et al.)
  job_hero_random         JOB: hero_random (10)
  job_hero_structure      JOB: hero_structure (10; train/test share structures)
  job_structure_disjoint  JOB: structure_disjoint (5 folds; proposal's hard split)
  job_hero_fast_slow      JOB: hero_fast_to_slow, hero_slow_to_fast
  sq_hero_random          SQ:  hero_random (10)
  sq_hero_fast_slow       SQ:  hero_fast_to_slow, hero_slow_to_fast
  job_to_sq               JOB+SQ: train JOB, test SQ (parts in_distribution / ood)
  tpch_random             TPC-H: HERO's random rule, seeds 0-4

Resuming: rerun the same command; (item, seed) pairs whose results exist are
skipped. Results are written when an (item, seed) finishes, so a stopped run
loses only the pair in progress. Settings that change results must match the
earlier run (checked against suite.json). Several processes may run different
--items into the same --output (use --no-report, then python -m
fcahbo.eval.report <output>).

Output: <output>/<item>/seed<k>/{summary,query_decisions,...}.parquet,
<output>/suite.json (configuration), and the report files of fcahbo.eval.report.
Deterministic methods run once (first seed); later seeds rerun only the
stochastic selectors (Bao) and their guarded variants.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from fcahbo.eval.run import (
    GUARDS,
    MODEL_AWARE_GUARDS,
    SELECTORS,
    STOCHASTIC_SELECTORS,
    run,
)
from fcahbo.io.hbo import HboWorkload
from fcahbo.io.plans import load_default_signatures
from fcahbo.io.splits import (
    LehmannSplits,
    cross_benchmark_split,
    hero_rule_random_splits,
    hero_splits,
    structure_disjoint_splits,
)


def _benchmark_queries(workload, benchmark):
    frame = workload.frame.loc[workload.frame["is_default"]]
    return sorted(frame.loc[frame["benchmark"] == benchmark, "query"])


def _signatures(workload, data):
    return load_default_signatures(workload, data)


# item -> (benchmarks, split builder(workload, args))
ITEMS = {
    "job_lehmann": (("JOB",), lambda w, a: LehmannSplits(a.lehmann, "job")),
    "job_hero_random": (("JOB",), lambda w, a: hero_splits(a.hero, "job", ["hero_random"])),
    "job_hero_structure": (("JOB",), lambda w, a: hero_splits(a.hero, "job", ["hero_structure"])),
    "job_structure_disjoint": (
        ("JOB",),
        lambda w, a: structure_disjoint_splits(_signatures(w, a.data), folds=5, seed=0),
    ),
    "job_hero_fast_slow": (
        ("JOB",),
        lambda w, a: hero_splits(a.hero, "job", ["hero_fast_to_slow", "hero_slow_to_fast"]),
    ),
    "sq_hero_random": (("SQ",), lambda w, a: hero_splits(a.hero, "sq", ["hero_random"])),
    "sq_hero_fast_slow": (
        ("SQ",),
        lambda w, a: hero_splits(a.hero, "sq", ["hero_fast_to_slow", "hero_slow_to_fast"]),
    ),
    "job_to_sq": (
        ("JOB", "SQ"),
        lambda w, a: cross_benchmark_split(
            _benchmark_queries(w, "JOB"), _benchmark_queries(w, "SQ"), _signatures(w, a.data)
        ),
    ),
    "tpch_random": (
        ("TPCH",),
        lambda w, a: hero_rule_random_splits(w.queries, range(5), "tpch_random"),
    ),
}

DEFAULT_SELECTORS = ("gbdt", "bao5", "bao26", "hero")
DEFAULT_GUARDS = ("gbdt_guard", "unseen_guard", "eraser", "eraser_s1")


# Settings that change results: a resumed suite must use the same ones.
RESULT_SETTINGS = (
    "dops", "selectors", "bare_selectors", "guards", "max_splits",
    "include_planning", "threshold", "data", "lehmann", "hero",
)


def _config(args) -> dict:
    """Configuration for suite.json; checks a resumed run matches the earlier one."""
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.pop("force", None)
    path = args.output / "suite.json"

    if path.exists():
        previous = json.loads(path.read_text())
        changed = {
            k: (previous.get(k), config[k])
            for k in RESULT_SETTINGS
            if k in previous and previous.get(k) != config[k]
        }
        has_results = any(args.output.glob("*/seed*/summary.parquet"))
        if changed and has_results and not args.force:
            lines = "\n".join(f"  {k}: was {old!r}, now {new!r}" for k, (old, new) in changed.items())
            raise SystemExit(
                f"{args.output} holds results made with other settings:\n{lines}\n"
                "Use the same settings to resume, another --output, or --force."
            )
        # Report the union of items and seeds run into this folder.
        config["items"] = list(dict.fromkeys(previous.get("items", []) + config["items"]))
        config["seeds"] = sorted(set(previous.get("seeds", [])) | set(config["seeds"]))

    return config


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--items", nargs="+", default=list(ITEMS), choices=list(ITEMS))
    parser.add_argument("--dops", type=int, nargs="+", default=[1, 16, 64],
                        help="proposal: all 384 (hint set, dop) candidates")
    parser.add_argument("--selectors", nargs="*", default=list(DEFAULT_SELECTORS),
                        help=f"bare and with every guard; choices: {sorted(SELECTORS)}")
    parser.add_argument("--bare-selectors", nargs="*", default=[], help="bare only")
    parser.add_argument("--guards", nargs="*", default=list(DEFAULT_GUARDS),
                        help=f"choices: {sorted(GUARDS) + sorted(MODEL_AWARE_GUARDS)}")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--max-splits", type=int, default=None,
                        help="first N splits per item (quick runs only)")
    parser.add_argument("--include-planning", action="store_true")
    parser.add_argument("--threshold", type=float, default=1.2)
    parser.add_argument("--data", default="datasets/hbo_bench")
    parser.add_argument("--lehmann", default="datasets/lehmann")
    parser.add_argument("--hero", default="datasets/hero")
    parser.add_argument("--output", type=Path, default=Path(".tmp/suite"))
    parser.add_argument("--no-report", action="store_true")
    parser.add_argument("--resamples", type=int, default=10_000, help="bootstrap resamples")
    parser.add_argument("--force", action="store_true",
                        help="rerun (item, seed) pairs that already have results")
    args = parser.parse_args(argv)

    args.output.mkdir(parents=True, exist_ok=True)
    config = _config(args)
    (args.output / "suite.json").write_text(json.dumps(config, indent=2))

    for item in args.items:
        benchmarks, build_splits = ITEMS[item]
        workload = HboWorkload(
            root=args.data,
            benchmarks=benchmarks,
            dops=args.dops,
            regression_threshold=args.threshold,
        )
        splits = build_splits(workload, args)
        names = splits.split_names[: args.max_splits] if args.max_splits else None

        for i, seed in enumerate(args.seeds):
            first = i == 0
            selectors = [s for s in args.selectors if first or s in STOCHASTIC_SELECTORS]
            bare = [s for s in args.bare_selectors if first or s in STOCHASTIC_SELECTORS]
            if not selectors and not bare:
                continue

            done = args.output / item / f"seed{seed}" / "summary.parquet"
            if done.exists() and not args.force:
                print(f"=== {item} seed {seed}: results exist, skipped (--force reruns)")
                continue

            started = time.time()
            print(f"\n=== {item} ({'+'.join(benchmarks)}, dops {args.dops}) seed {seed}")
            run(
                workload,
                splits,
                args.output / item / f"seed{seed}",
                include_planning=args.include_planning,
                selectors=selectors,
                bare_selectors=bare,
                guards=args.guards,
                seed=seed,
                split_names=names,
                references=first,
            )
            print(f"=== {item} seed {seed} done in {time.time() - started:.0f} s")

    if not args.no_report:
        from fcahbo.eval.report import main as report_main

        report_main([str(args.output), "--resamples", str(args.resamples)])


if __name__ == "__main__":
    main()
