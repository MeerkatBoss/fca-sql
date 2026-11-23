"""Flatten SPQD (Kepler) execution results into tidy Parquet tables.

Per template writes OUT/runs/<template>.parquet with one row per executed
(instance, candidate plan) cell; skipped cells are dropped.
Latency follows Kepler's DatabaseSimulator: if any repetition timed out,
latency = max recorded value (a lower bound, timed_out=True); otherwise the median.
Also writes OUT/instances.parquet (one row per instance) and OUT/candidates.parquet
(pg_hint_plan hint string of every candidate plan).
"""
import gc
import json
import statistics
import sys
from pathlib import Path

import pandas as pd

ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
(OUT / "runs").mkdir(parents=True, exist_ok=True)
res_dir = ROOT / "execution_data" / "results"
hint_dir = ROOT / "execution_data" / "hints"
only = set(sys.argv[3:])

inst_rows, cand_rows = [], []
for tdir in sorted(res_dir.iterdir()):
    t = tdir.name
    if only and t not in only:
        continue
    out_f = OUT / "runs" / f"{t}.parquet"
    meta = json.load(open(tdir / "execution_output" / f"stack_{t}_metadata.json"))[t]
    cover = set(meta["plan_cover"])
    hints = json.load(open(hint_dir / t / "stack" / f"pg_hints_stack_{t}.json"))[t]
    for i, h in enumerate(hints):
        cand_rows.append({"template": t, "candidate": i, "hints": h["hints"], "source": h["source"],
                          "in_plan_cover": i in cover})
    data = json.load(open(tdir / "execution_output" / f"stack_{t}.json"))[t]
    c_inst, c_cand, c_lat, c_to = [], [], [], []
    for iid, (params, v) in enumerate(data.items()):
        res = v["results"]
        default_to = isinstance(res, dict) or "default_timed_out" in res
        best_c, best_l, def_l = None, None, None
        if not default_to:
            for c, reps in enumerate(res):
                if any("skipped" in r for r in reps):
                    continue
                if any("timed_out" in r for r in reps):
                    lat, to = max(next(iter(r.values())) for r in reps), True
                else:
                    lat, to = statistics.median(r["duration_ms"] for r in reps), False
                c_inst.append(iid); c_cand.append(c); c_lat.append(lat); c_to.append(to)
                if c == v.get("default"):
                    def_l = lat
                if not to and (best_l is None or lat < best_l):
                    best_c, best_l = c, lat
        inst_rows.append({"template": t, "instance_id": iid, "params": params,
                          "default_candidate": v.get("default"), "default_timed_out": default_to,
                          "default_latency_ms": def_l, "best_candidate": best_c, "best_latency_ms": best_l,
                          "timeout_ms": v.get("timeout_ms"), "result_rows": v.get("rows")})
    df = pd.DataFrame({"instance_id": pd.Series(c_inst, dtype="int32"),
                       "candidate": pd.Series(c_cand, dtype="int16"),
                       "latency_ms": pd.Series(c_lat, dtype="float32"),
                       "timed_out": c_to})
    df.insert(0, "template", t)
    df["template"] = df["template"].astype("category")
    df.to_parquet(out_f, index=False)
    print(t, len(data), len(df), flush=True)
    del data, df, c_inst, c_cand, c_lat, c_to
    gc.collect()

inst = pd.DataFrame(inst_rows)
inst["rel_default_vs_best"] = inst.default_latency_ms / inst.best_latency_ms
inst.to_parquet(OUT / "instances.parquet", index=False)
pd.DataFrame(cand_rows).to_parquet(OUT / "candidates.parquet", index=False)
