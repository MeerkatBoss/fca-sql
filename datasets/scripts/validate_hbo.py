"""Validate the released HBO tables against stats.md and PDF page 19.

Usage from the repository root:
    python datasets/scripts/validate_hbo.py datasets
"""

import gzip
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("datasets")
HBO = ROOT / "hbo_bench"

def expect(name, actual, expected):
    if actual != expected:
        raise AssertionError(
            f"{name}: expected {expected!r}, got {actual!r}"
        )


def logical_plan_signature(plan):
    """Operators, relations, aliases and ordered tree structure."""
    return (
        plan.get("Node Type"),
        plan.get("Relation Name"),
        plan.get("Alias"),
        tuple(
            logical_plan_signature(child)
            for child in plan.get("Plans", [])
        ),
    )


runs = pd.read_parquet(HBO / "hbo_runs.parquet")
expect("hbo_runs shape", runs.shape, (67_200, 21))

nondefault = runs[runs["hintset"] != 0]


# Source: datasets/stats.md, hbo_bench table.
STATS = {
    "JOB": {
        "queries": 113,
        "pairs": 43_053,
        "timeouts": 0.311,
        "same_plan": 0.074,
        "distinct_plans": 12_306,
        "improvement": 0.106,
        "regression": 0.548,
        "safe": 0.346,
        "best_improved_share": 0.478,
    },
    "SQ": {
        "queries": 40,
        "pairs": 15_240,
        "timeouts": 0.309,
        "same_plan": 0.027,
        "distinct_plans": 6_355,
        "improvement": 0.179,
        "regression": 0.552,
        "safe": 0.269,
        "best_improved_share": 0.633,
    },
    "TPCH": {
        "queries": 22,
        "pairs": 8_382,
        "timeouts": 0.337,
        "same_plan": 0.150,
        "distinct_plans": 1_285,
        "improvement": 0.067,
        "regression": 0.537,
        "safe": 0.397,
        "best_improved_share": 0.242,
    },
}

finished = nondefault[~nondefault["timed_out"]]

best = finished.groupby(
    ["benchmark", "dop", "query"]
)["rel_latency"].min()

best_improved = (best <= 1 / 1.2).groupby(
    level="benchmark"
).mean()

for benchmark, expected in STATS.items():
    group = nondefault[
        nondefault["benchmark"] == benchmark
    ]
    all_default_included = runs[
        runs["benchmark"] == benchmark
    ]

    # As in datasets/scripts/profile.py:
    # pair/label statistics exclude default rows, but distinct plans
    # are counted over all rows, including hintset=0.
    distinct_plans = (
        all_default_included[["dop", "query", "plan_id"]]
        .drop_duplicates()
        .shape[0]
    )
    labels = group["label"].value_counts(normalize=True)

    actual = {
        "queries": int(group["query"].nunique()),
        "pairs": len(group),
        "timeouts": round(float(group["timed_out"].mean()), 3),
        "same_plan": round(
            float(group["same_plan_as_default"].mean()),
            3,
        ),
        "distinct_plans": distinct_plans,
        "improvement": round(
            float(labels.get("improvement", 0.0)),
            3,
        ),
        "regression": round(
            float(labels.get("regression", 0.0)),
            3,
        ),
        "safe": round(float(labels.get("safe", 0.0)), 3),
        "best_improved_share": round(
            float(best_improved.loc[benchmark]),
            3,
        ),
    }

    for metric, expected_value in expected.items():
        expect(
            f"stats/{benchmark}/{metric}",
            actual[metric],
            expected_value,
        )

    print(
        f"stats.md {benchmark}: OK "
        f"({actual['pairs']} non-default pairs, "
        f"{actual['distinct_plans']} distinct plans)"
    )


# Source: PDF page 19, label distribution at dop=64.
# Tuple: pairs, same-plan, regressions, timeouts, improvements.
PAGE_19 = {
    "JOB": (14_351, 1_066, 7_621, 4_210, 1_596),
    "SQ": (5_080, 124, 2_656, 1_441, 1_026),
    "TPCH": (2_794, 446, 1_524, 955, 232),
}

dop64 = nondefault[nondefault["dop"] == 64]

for benchmark, expected in PAGE_19.items():
    group = dop64[dop64["benchmark"] == benchmark]

    actual = (
        len(group),
        int(group["same_plan_as_default"].sum()),
        int((group["label"] == "regression").sum()),
        int(group["timed_out"].sum()),
        int((group["label"] == "improvement").sum()),
    )

    expect(f"PDF page 19/{benchmark}", actual, expected)
    print(f"PDF page 19 {benchmark}: OK {actual}")


# PDF page 19: 113 JOB queries, 88 logical default-plan signatures.
defaults = runs[
    (runs["benchmark"] == "JOB")
    & (runs["dop"] == 64)
    & (runs["hintset"] == 0)
]
expect("JOB/dop64 default rows", len(defaults), 113)

default_keys = set(
    zip(defaults["query"], defaults["plan_id"])
)
found_default_keys = set()
default_signatures = set()

with gzip.open(HBO / "hbo_plans.jsonl.gz", "rt") as source:
    for line in source:
        record = json.loads(line)

        if record["benchmark"] != "JOB":
            continue
        if int(record["dop"]) != 64:
            continue

        key = (record["query"], record["plan_id"])
        if key not in default_keys:
            continue

        found_default_keys.add(key)
        default_signatures.add(
            logical_plan_signature(record["explain"]["Plan"])
        )

expect(
    "JOB/dop64 default plans found",
    found_default_keys,
    default_keys,
)
expect(
    "JOB/dop64 logical default-plan signatures",
    len(default_signatures),
    88,
)
print("PDF page 19 JOB default-plan signatures: OK (88)")

sql = pd.read_csv(HBO / "hbo_queries_sql.csv")

for benchmark in ("JOB", "SQ"):
    run_names = set(
        runs.loc[runs["benchmark"] == benchmark, "query"]
    )
    sql_group = sql[sql["benchmark"] == benchmark]
    sql_names = set(sql_group["query"])

    expect(f"{benchmark} SQL names", sql_names, run_names)
    expect(
        f"{benchmark} missing SQL count",
        int(sql_group["sql"].isna().sum()),
        0,
    )
    print(f"{benchmark} SQL names and text: OK ({len(sql_names)})")


lehmann = pd.read_csv(ROOT / "lehmann/lehmann_splits.csv")
job_splits = lehmann[lehmann["workload"] == "job"]
job_names = set(
    runs.loc[runs["benchmark"] == "JOB", "query"]
)

expect(
    "Lehmann JOB names",
    set(job_splits["query"]),
    job_names,
)
expect(
    "Lehmann JOB split count",
    job_splits["split"].nunique(),
    9,
)

for split_name, group in job_splits.groupby("split"):
    train = set(group.loc[group["set"] == "train", "query"])
    test = set(group.loc[group["set"] == "test", "query"])

    if not train or not test:
        raise AssertionError(
            f"{split_name}: empty train or test set"
        )

    expect(
        f"{split_name} train/test intersection",
        train & test,
        set(),
    )
    expect(
        f"{split_name} train/test union",
        train | test,
        job_names,
    )

print("Lehmann JOB names and 9 splits: OK")
print("ALL HBO RELEASE CHECKS PASSED")