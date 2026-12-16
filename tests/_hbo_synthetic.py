"""Synthetic raw hbo_runs table with the parquet schema, for tests without the dataset."""

import hashlib

import pandas as pd

from fcahbo.features.tabular import HINT_FEATURES


def synthetic_raw(
    queries=("qa", "qb"),
    dops=(16, 64),
    benchmark="JOB",
    default_ms=None,
    overrides=None,
):
    """One row per (query, dop, hintset) with every parquet column.

    Defaults: runtime = default_ms[(query, dop)] * (1 + hintset / 100); plan id
    differs per hintset and dop, except hintset 1, which keeps the default plan.
    overrides maps (query, dop, hintset) -> dict of column values.
    """
    default_ms = default_ms or {}
    overrides = overrides or {}
    rows = []

    for query in queries:
        for dop in dops:
            base = float(default_ms.get((query, dop), 100.0))
            for hintset in range(128):
                plan_key = 0 if hintset == 1 else hintset
                row = {
                    "benchmark": benchmark,
                    "dop": dop,
                    "query": query,
                    "hintset": hintset,
                    "plan_id": hashlib.sha1(
                        f"{query}/{dop}/{plan_key}".encode()
                    ).hexdigest()[:12],
                    "planning_ms": 10 + hintset % 5,
                    "est_total_cost": 1000.0 + hintset,
                    "est_rows": 10.0 ** (1 + hintset % 6),
                    "timed_out": False,
                    "exec_ms": base * (1 + hintset / 100),
                }
                for i, name in enumerate(HINT_FEATURES):
                    row[name] = bool((hintset >> (6 - i)) & 1)
                row.update(overrides.get((query, dop, hintset), {}))
                if row["timed_out"]:
                    row["exec_ms"] = None
                rows.append(row)

    frame = pd.DataFrame(rows)

    # Same derived columns as datasets/scripts/hbo_tidy.py (same-dop default).
    same_dop = frame.loc[frame["hintset"] == 0].set_index(["query", "dop"])
    keys = pd.MultiIndex.from_arrays([frame["query"], frame["dop"]])
    frame["default_exec_ms"] = same_dop["exec_ms"].reindex(keys).to_numpy()
    default_plan = same_dop["plan_id"].reindex(keys).to_numpy()
    frame["same_plan_as_default"] = frame["plan_id"].to_numpy() == default_plan
    frame["rel_latency"] = frame["exec_ms"] / frame["default_exec_ms"]
    frame["label"] = "safe"
    frame.loc[(frame["rel_latency"] >= 1.2) | frame["timed_out"], "label"] = "regression"
    frame.loc[frame["rel_latency"] <= 1 / 1.2, "label"] = "improvement"

    return frame
