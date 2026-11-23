"""Attach SQL text to hbo_bench JOB and SQ queries.

Usage: hbo_sql.py <hbo_runs.parquet> <job_sql_dir> <bao_sample_queries_dir> <out.csv>
"""
import sys
from pathlib import Path

import pandas as pd

runs, job_dir, sq_dir, out = sys.argv[1:5]
d = pd.read_parquet(runs)
rows = []
for bench, src in (("JOB", job_dir), ("SQ", sq_dir)):
    for q in sorted(d.loc[d.benchmark == bench, "query"].unique()):
        p = Path(src) / f"{q}.sql"
        rows.append({"benchmark": bench, "query": q, "sql": p.read_text() if p.exists() else None})
s = pd.DataFrame(rows)
s.to_csv(out, index=False)
print(f"{len(s)} queries, {s.sql.isna().sum()} without SQL")
