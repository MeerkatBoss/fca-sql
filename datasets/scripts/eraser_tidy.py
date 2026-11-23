"""Flatten Eraser (Lero candidate plans on PostgreSQL) into tidy tables.

Each line of a data file is: <query id>#####<plan 0>#####<plan 1>...
Plan 0 is the PostgreSQL default plan (Eraser's lero_test.select_pg_plan_times);
the rest are Lero's candidate plans, all with EXPLAIN ANALYZE output.
"""
import gzip
import json
import sys
from pathlib import Path

import pandas as pd

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
files = {}
for b in ("job", "stats", "tpch"):
    files[(b, "test")] = D / f"{b}_test"
    files[(b, "train")] = D / f"lero_{b}4.log.training"  # 4 = 100% of training data, supersets 1..3

rows = []
with gzip.open(OUT / "eraser_plans.jsonl.gz", "wt") as po:
    for (b, split), f in files.items():
        seen = {}  # stats-train repeats some query ids; number each occurrence
        for line in open(f):
            parts = line.rstrip("\n").split("#####")
            q = parts[0]
            inst = seen[q] = seen.get(q, -1) + 1
            for i, p in enumerate(parts[1:]):
                plan = json.loads(p)[0]
                rows.append({"benchmark": b, "split": split, "query": q, "instance": inst, "candidate": i,
                             "is_pg_default": i == 0,
                             "planning_ms": plan.get("Planning Time"),
                             "exec_ms": plan.get("Execution Time"),
                             "est_total_cost": plan["Plan"]["Total Cost"]})
                po.write(json.dumps({"benchmark": b, "split": split, "query": q, "instance": inst, "candidate": i,
                                    "plan": plan}) + "\n")

df = pd.DataFrame(rows)
key = ["benchmark", "split", "query", "instance"]
dflt = df[df.is_pg_default].set_index(key).exec_ms.rename("default_exec_ms")
assert dflt.index.is_unique, "one default plan per (query, instance)"
df = df.join(dflt, on=key)
df["rel_latency"] = df.exec_ms / df.default_exec_ms
df.to_parquet(OUT / "eraser_runs.parquet", index=False)

sql = []
for b in ("job", "stats", "tpch"):
    for line in open(D / f"{b}4.txt"):
        q, s = line.rstrip("\n").split("#####", 1)
        sql.append({"benchmark": b, "query": q, "sql": s})
pd.DataFrame(sql).to_csv(OUT / "eraser_train_queries_sql.csv", index=False)
print(df.groupby(["benchmark", "split"]).agg(queries=("query", "nunique"), plans=("candidate", "size")))
