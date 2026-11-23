"""Flatten hbo_bench raw JSON into tidy tables.

Outputs (in OUT dir):
  hbo_runs.parquet   one row per (benchmark, dop, query, hintset)
  hbo_plans.jsonl.gz one row per distinct (benchmark, dop, query, plan_id): EXPLAIN + EXPLAIN ANALYZE JSON
"""
import gzip
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

RAW, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
HINTS = ["nestloop", "mergejoin", "hashjoin", "bitmapscan", "indexonlyscan", "indexscan", "seqscan"]
BENCH = {"JOB": "JOB", "sample_queries": "SQ", "tpch_10gb": "TPCH"}

rows = []
with gzip.open(OUT / "hbo_plans.jsonl.gz", "wt") as plans_out:
    for dop in (1, 16, 64):
        for fname, bname in BENCH.items():
            raw = json.load(open(RAW / f"dop{dop}" / f"{fname}.json"))
            for qname, qd in raw.items():
                seen = set()
                for hs, ep in qd["hs_to_explain_plan"].items():
                    key = json.dumps(ep)
                    pid = hashlib.sha1(key.encode()).hexdigest()[:12]
                    eap = qd["explain_plan_to_explain_analyze_plan"][key]
                    timed_out = "Timeout" in eap
                    hs = int(hs)
                    row = {
                        "benchmark": bname, "dop": dop, "query": qname.removesuffix(".sql"),
                        "hintset": hs, "plan_id": pid,
                        "planning_ms": qd["hs_to_planning_time"][str(hs)],
                        "est_total_cost": ep["Plan"]["Total Cost"],
                        "est_rows": ep["Plan"]["Plan Rows"],
                        "timed_out": timed_out,
                        "exec_ms": None if timed_out else eap["Total Runtime"],
                    }
                    # bit i (from the most significant of 7) set => operator i disabled
                    for i, h in enumerate(HINTS):
                        row[f"off_{h}"] = bool((hs >> (len(HINTS) - 1 - i)) & 1)
                    rows.append(row)
                    if pid not in seen:
                        seen.add(pid)
                        plans_out.write(json.dumps({
                            "benchmark": bname, "dop": dop, "query": row["query"], "plan_id": pid,
                            "explain": ep, "explain_analyze": None if timed_out else eap,
                        }) + "\n")
            del raw

df = pd.DataFrame(rows)
d = df[df.hintset == 0].set_index(["benchmark", "dop", "query"])
df = df.join(d[["exec_ms", "plan_id"]].rename(columns={"exec_ms": "default_exec_ms", "plan_id": "default_plan_id"}),
             on=["benchmark", "dop", "query"])
df["same_plan_as_default"] = df.plan_id == df.default_plan_id
df["rel_latency"] = df.exec_ms / df.default_exec_ms
df["label"] = "safe"
df.loc[(df.rel_latency >= 1.2) | df.timed_out, "label"] = "regression"
df.loc[df.rel_latency <= 1 / 1.2, "label"] = "improvement"
df = df.drop(columns="default_plan_id")
df.to_parquet(OUT / "hbo_runs.parquet", index=False)
print(df.shape)
print(df[df.hintset != 0].groupby(["benchmark", "dop"]).label.value_counts(normalize=True).unstack().round(3))
