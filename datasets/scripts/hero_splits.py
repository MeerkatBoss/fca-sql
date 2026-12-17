"""Extract HERO's published train/test splits into lehmann_splits.csv format.

HERO (zinchse/hero @9d267c1) stores, per experiment, a report with the queries
it was trained and tested on (``predictions``). This script reads them from
``src/hero/experiments/emulation/artifacts`` and writes one row per
(workload, split, set, query):

  hero_random_<seed>      JOB, SQ: 50/50 random query split, seeds 0-9
  hero_structure_<seed>   JOB: queries grouped by default logical plan, groups of
                          size 1 dropped, each group split 50/50 (seeds 0-9).
                          Train and test SHARE plan structures by construction.
                          Seeds 4 and 5 are identical in HERO's artifact; both
                          are kept, as HERO averaged over all ten.
  hero_fast_to_slow       JOB, SQ: queries with default end-to-end time > 1 s,
                          train on those below the median, test on the rest
  hero_slow_to_fast       the reverse

For each split every HERO report (model x search setting) must list the same
train and test queries; the script checks this. In HERO's SQ fast/slow files
the JOB split is stored as well (the notebook did not reset its report list);
runs are assigned to a benchmark by the queries they contain.

Usage: python hero_splits.py HERO_ROOT HBO_RUNS_PARQUET OUT_CSV
"""

import json
import sys
from pathlib import Path

import pandas as pd


ARTIFACTS = Path("src/hero/experiments/emulation/artifacts")

FILES = {
    # (file, workload): split-name template
    ("JOB_random_split_reports.json", "job"): "hero_random_{i}",
    ("SQ_random_split_reports.json", "sq"): "hero_random_{i}",
    ("JOB_structure_reports.json", "job"): "hero_structure_{i}",
    ("JOB_fast_reports.json", "job"): "hero_fast_to_slow",
    ("JOB_slow_reports.json", "job"): "hero_slow_to_fast",
    ("SQ_fast_reports.json", "sq"): "hero_fast_to_slow",
    ("SQ_slow_reports.json", "sq"): "hero_slow_to_fast",
}

EXPECTED_SPLITS = {"hero_random_{i}": 10, "hero_structure_{i}": 10}


def _queries(report) -> tuple[str, ...]:
    return tuple(p[0] for p in report["predictions"])


def splits_in(reports: list[dict], benchmark_queries: set[str]) -> list[tuple[set, set]]:
    """(train, test) per experiment run, in file order, for one benchmark.

    Reports come in runs: one train and one test report per (model, search
    setting). A run ends when a (model, setting, side) key repeats. Every report
    of a run must list the same queries. Runs are kept even when two seeds give
    the same split (HERO's structure seeds 4 and 5 do): HERO averaged over them.
    """
    def key(report):  # the side only: "JOB[train]" and "SQ[train]" are both train
        return report["model"], report["searching_settings"], report["workload"].endswith("[train]")

    runs: list[list[dict]] = [[]]
    for report in reports:
        if any(key(r) == key(report) for r in runs[-1]):
            runs.append([])
        runs[-1].append(report)

    pairs = []
    for run in runs:
        trains = {frozenset(_queries(r)) for r in run if r["workload"].endswith("[train]")}
        tests = {frozenset(_queries(r)) for r in run if r["workload"].endswith("[test]")}
        if len(trains) != 1 or len(tests) != 1:
            raise ValueError("Reports of one run disagree on the train/test queries")
        train, test = trains.pop(), tests.pop()
        if train | test <= benchmark_queries:
            pairs.append((set(train), set(test)))
        elif (train | test) & benchmark_queries:
            raise ValueError("A run mixes benchmarks")
    return pairs


def main(hero_root: str, runs_path: str, out: str) -> None:
    runs = pd.read_parquet(runs_path, columns=["benchmark", "query"]).drop_duplicates()
    by_benchmark = {
        "job": set(runs.loc[runs["benchmark"] == "JOB", "query"]),
        "sq": set(runs.loc[runs["benchmark"] == "SQ", "query"]),
    }

    rows = []
    for (name, workload), template in FILES.items():
        reports = json.loads((Path(hero_root) / ARTIFACTS / name).read_text())
        pairs = splits_in(reports, by_benchmark[workload])

        expected = EXPECTED_SPLITS.get(template, 1)
        if len(pairs) != expected:
            raise ValueError(f"{name}: expected {expected} splits, found {len(pairs)}")

        for i, (train, test) in enumerate(pairs):
            if train & test:
                raise ValueError(f"{name} split {i}: train/test overlap")
            split = template.format(i=i)
            rows += [(workload, split, "train", q) for q in sorted(train)]
            rows += [(workload, split, "test", q) for q in sorted(test)]

    frame = pd.DataFrame(rows, columns=["workload", "split", "set", "query"])
    if frame.duplicated(["workload", "split", "set", "query"]).any():
        raise ValueError("Duplicate rows")

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(out, index=False)

    sizes = frame.groupby(["workload", "split", "set"]).size().unstack()
    print(f"Wrote {out}: {frame['split'].nunique()} split names, {len(frame)} rows")
    print(sizes.groupby(level=0).agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
