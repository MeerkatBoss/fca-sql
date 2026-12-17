"""Evaluate selectors and selector + guard compositions on one workload and split set.

    python -m fcahbo.eval.run                          # JOB, dop 64, Lehmann splits
    python -m fcahbo.eval.run --dops 1 16 64           # 384 candidates per query
    python -m fcahbo.eval.run --include-planning
    python -m fcahbo.eval.run --selectors gbdt bao5 bao26 --seed 1

All split families and benchmarks at once: ``python -m fcahbo.eval.suite``.
"""

import argparse
from pathlib import Path

import pandas as pd

from fcahbo.eval.baselines import best_global_hint_policy
from fcahbo.eval.metrics import guard_comparison_metrics
from fcahbo.eval.offline import OfflineEvaluator, default_policy
from fcahbo.gbdt import GbdtSelector
from fcahbo.guards import GbdtRegressionGuard, UnseenFeatureGuard
from fcahbo.io.hbo import HboWorkload
from fcahbo.io.splits import LehmannSplits, SplitSet
from fcahbo.policies import GuardedPolicy, SelectorPolicy
from fcahbo.selectors import HeroLikeSelector
from fcahbo.workload import Unsupported


METRIC_COLUMNS = [
    "workload_ms",
    "e2e_boost",
    "boost_of_optimum",
    "R",
    "B",
    "gm_speedup",
    "p95_latency_ms",
    "p99_latency_ms",
    "degradation_rate",
    "timeout_rate",
    "censored_rate",
]


def candidate_text(candidate) -> str | None:
    if candidate is None:
        return None
    if isinstance(candidate, tuple):
        return ":".join(map(str, candidate))
    return str(candidate)


# --------------------------------------------------------------------- registry


def _bao(arms):
    def build(workload, train, seed):
        from fcahbo.ports.bao import BaoSelector

        return BaoSelector(workload, train, arms=arms, seed=seed)

    return build


def _hero(workload, train, seed):
    from fcahbo.ports.hero import HeroSelector

    return HeroSelector(workload, train)


def _fastgres(workload, train, seed):
    from fcahbo.ports.fastgres import FastgresSelector

    # Needs FCAHBO_FASTGRES_DB_INFO (IMDb statistics from the lab server).
    return FastgresSelector(workload, train)


def _eraser(stage1):
    def build(workload, train, seed, selector):
        from fcahbo.ports.eraser import EraserGuard

        return EraserGuard(workload, train, selector, stage1=stage1)

    return build


# name -> factory(workload, train_queries, seed)
SELECTORS = {
    "hero": _hero,
    "fastgres": _fastgres,
    "gbdt": lambda w, train, seed: GbdtSelector(w, train),
    "hero_like": lambda w, train, seed: HeroLikeSelector(w, train),
    "bao5": _bao("bao5"),
    "bao26": _bao("bao26"),
    "bao_all": _bao("all"),
}

# Selectors whose result depends on the seed; others are run once.
STOCHASTIC_SELECTORS = {"bao5", "bao26", "bao_all"}

GUARDS = {
    "gbdt_guard": lambda w, train, seed: GbdtRegressionGuard(w, train),
    "unseen_guard": lambda w, train, seed: UnseenFeatureGuard(w, train),
}

# Guards that need the selector they protect (built once per selector).
# Eraser's faithful plan choice is the "[next]" variant; see fcahbo/ports/eraser.py.
MODEL_AWARE_GUARDS = {
    "eraser": _eraser("none"),        # stage 2 only
    "eraser_s1": _eraser("all"),      # + stage-1 filter on every unseen category
}

DEFAULT_SELECTORS = ("gbdt",)            # run bare and with every guard
DEFAULT_BARE_SELECTORS = ("hero_like",)  # run bare only
DEFAULT_GUARDS = ("gbdt_guard", "unseen_guard")


# --------------------------------------------------------------------- policies


def build_policies(
    workload,
    evaluator,
    train,
    selectors=DEFAULT_SELECTORS,
    bare_selectors=DEFAULT_BARE_SELECTORS,
    guards=DEFAULT_GUARDS,
    seed=0,
    references=True,
    log=print,
):
    """References, bare selectors, then every guarded selector x guard.

    Returns (policies, bare_of, skipped): bare_of maps a guarded policy to its
    bare selector; skipped lists (name, reason) of Unsupported combinations.
    """
    unknown = (set(selectors) | set(bare_selectors)) - set(SELECTORS)
    unknown |= set(guards) - set(GUARDS) - set(MODEL_AWARE_GUARDS)
    if unknown:
        raise ValueError(f"Unknown selectors/guards: {sorted(unknown)}")

    policies, bare_of, skipped = {}, {}, []

    def skip(name, error):
        skipped.append((name, str(error)))
        log(f"skipping {name}: {error}")

    if references:
        policies["default"] = default_policy
        policies["oracle"] = evaluator.oracle_policy()
        policies["best_global"] = best_global_hint_policy(workload, train)

    built = {}
    for name in dict.fromkeys([*bare_selectors, *selectors]):
        try:
            built[name] = SELECTORS[name](workload, train, seed)
        except Unsupported as error:
            skip(name, error)

    shared_guards = {}
    for name in guards:
        if name in GUARDS:
            try:
                shared_guards[name] = GUARDS[name](workload, train, seed)
            except Unsupported as error:
                skip(name, error)

    built_guards = {}
    for name in selectors:
        if name not in built:
            continue
        for guard in guards:
            try:
                if guard in shared_guards:
                    built_guards[(name, guard)] = shared_guards[guard]
                elif guard in MODEL_AWARE_GUARDS:
                    built_guards[(name, guard)] = MODEL_AWARE_GUARDS[guard](
                        workload, train, seed, built[name]
                    )
            except Unsupported as error:
                skip(f"{name}+{guard}", error)

    for name in dict.fromkeys([*bare_selectors, *selectors]):
        if name in built:
            policies[name] = SelectorPolicy(built[name])

    for on_veto, suffix in (("default", ""), ("next", "[next]")):
        # "default" (veto -> default plan) is the main result; "next" the ablation.
        for name in selectors:
            for guard in guards:
                if (name, guard) not in built_guards:
                    continue
                policy_name = f"{name}+{guard}{suffix}"
                policies[policy_name] = GuardedPolicy(
                    built[name], built_guards[(name, guard)], mode="strict", on_veto=on_veto
                )
                bare_of[policy_name] = name

    return policies, bare_of, skipped


# -------------------------------------------------------------------------- run


def run(
    workload,
    splits: SplitSet,
    output: Path,
    include_planning: bool = False,
    selectors=DEFAULT_SELECTORS,
    bare_selectors=DEFAULT_BARE_SELECTORS,
    guards=DEFAULT_GUARDS,
    seed: int = 0,
    split_names=None,
    references: bool = True,
    verbose: bool = True,
) -> dict[str, pd.DataFrame]:
    output.mkdir(parents=True, exist_ok=True)
    evaluator = OfflineEvaluator(workload, include_planning=include_planning)
    log = print if verbose else (lambda *_: None)

    summaries, all_records, all_events, comparisons, skipped_rows = [], [], [], [], []

    for split_name in split_names or splits.split_names:
        train = splits.queries(split_name, "train")
        test = splits.queries(split_name, "test")
        family = splits.family(split_name)
        parts = splits.parts(split_name)

        policies, bare_of, skipped = build_policies(
            workload, evaluator, train, selectors, bare_selectors, guards, seed,
            references, log,
        )
        skipped_rows += [
            {"split": split_name, "seed": seed, "policy": name, "reason": reason}
            for name, reason in skipped
        ]
        bare_records = {}

        for policy_name, policy in policies.items():
            metrics = evaluator.evaluate(policy, test)

            summaries.append({
                "split_type": family,
                "split": split_name,
                "policy": policy_name,
                "seed": seed,
                **metrics,
            })

            records = evaluator.records_.copy()
            records.insert(0, "policy", policy_name)
            records.insert(0, "seed", seed)
            records.insert(0, "split", split_name)
            records.insert(0, "split_type", family)
            records["part"] = records["query"].map(parts)
            for column in ("proposed", "final", "candidate"):
                records[column] = records[column].map(candidate_text)
            all_records.append(records)

            if policy_name in SELECTORS:
                bare_records[policy_name] = evaluator.records_.copy()

            if not evaluator.events_.empty:
                events = evaluator.events_.copy()
                events.insert(0, "policy", policy_name)
                events.insert(0, "seed", seed)
                events.insert(0, "split", split_name)
                events["candidate"] = events["candidate"].map(candidate_text)
                all_events.append(events)

            if policy_name in bare_of:
                bare = bare_records.get(bare_of[policy_name])
                if bare is None:
                    raise RuntimeError("Bare selector must be evaluated first")
                comparisons.append({
                    "split_type": family,
                    "split": split_name,
                    "policy": policy_name,
                    "selector": bare_of[policy_name],
                    "seed": seed,
                    **guard_comparison_metrics(bare, evaluator.records_),
                })

            log(
                f"{split_name:24s} {policy_name:26s} "
                f"boost={metrics['e2e_boost']:+.4f} "
                f"R={metrics['R']:.3f} B={metrics['B']:.3f} "
                f"GM={metrics['gm_speedup']:.4f}"
            )

    tables = {
        "summary": pd.DataFrame(summaries),
        "query_decisions": pd.concat(all_records, ignore_index=True),
        "guard_comparisons": pd.DataFrame(comparisons),
        "guard_events": (
            pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame()
        ),
        "skipped": pd.DataFrame(skipped_rows, columns=["split", "seed", "policy", "reason"]),
    }

    grouped = (
        tables["summary"]
        .groupby(["split_type", "policy"])[METRIC_COLUMNS]
        .agg(["mean", "std"])
    )
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    tables["grouped_summary"] = grouped.reset_index()

    for name, table in tables.items():
        table.to_parquet(output / f"{name}.parquet", index=False)

    return tables


def main(argv=None) -> dict[str, pd.DataFrame]:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="datasets/hbo_bench")
    parser.add_argument("--splits", default="datasets/lehmann")
    parser.add_argument("--dops", type=int, nargs="+", default=[64])
    parser.add_argument("--default-dop", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=1.2)
    parser.add_argument("--include-planning", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--selectors", nargs="*", default=list(DEFAULT_SELECTORS),
        help=f"run bare and with every guard; choices: {sorted(SELECTORS)}",
    )
    parser.add_argument(
        "--bare-selectors", nargs="*", default=list(DEFAULT_BARE_SELECTORS),
        help="run bare only",
    )
    parser.add_argument(
        "--guards", nargs="*", default=list(DEFAULT_GUARDS),
        help=f"choices: {sorted(GUARDS) + sorted(MODEL_AWARE_GUARDS)}",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--split-names", nargs="*", default=None, help="subset of Lehmann splits"
    )
    args = parser.parse_args(argv)

    workload = HboWorkload(
        root=args.data,
        benchmarks="JOB",
        dops=args.dops,
        default_dop=args.default_dop,
        regression_threshold=args.threshold,
    )
    splits = LehmannSplits(root=args.splits, workload="job")

    output = args.output or Path(".tmp") / (
        f"job_dop{'-'.join(map(str, workload.dops))}"
        f"{'_planning' if args.include_planning else ''}"
    )

    tables = run(
        workload,
        splits,
        output,
        include_planning=args.include_planning,
        selectors=args.selectors,
        bare_selectors=args.bare_selectors,
        guards=args.guards,
        seed=args.seed,
        split_names=args.split_names,
    )

    print(
        f"\n{workload!r}\nSaved to {output}: "
        f"{tables['summary']['policy'].nunique()} policies x "
        f"{tables['summary']['split'].nunique()} splits"
    )
    return tables


if __name__ == "__main__":
    main()
