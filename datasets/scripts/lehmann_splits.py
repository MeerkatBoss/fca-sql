"""Collect Lehmann et al. train/test splits from bao/queries/<workload>__<split>/{train,test}/*.sql.

Usage: lehmann_splits.py <lqo_ml_perspective repo> <out.csv>
"""
import sys
from pathlib import Path

import pandas as pd

root, out = Path(sys.argv[1]) / "bao" / "queries", sys.argv[2]
rows = []
for d in sorted(root.glob("*__*")):
    workload, split = d.name.split("__")
    for s in ("train", "test"):
        for f in sorted((d / s).glob("*.sql")):
            rows.append({"workload": workload, "split": split, "set": s, "query": f.stem})
df = pd.DataFrame(rows)
df.to_csv(out, index=False)
print(df.groupby(["workload", "split", "set"]).size().unstack())
