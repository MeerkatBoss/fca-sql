"""Profile the tidy tables and print summary tables (markdown)."""
import glob
import sys
from pathlib import Path

import pandas as pd

O = Path(sys.argv[1])
pd.set_option("display.width", 200)


def md(df):
    print(df.to_markdown() + "\n")


# hbo_bench
h = pd.read_parquet(O / "hbo_bench/hbo_runs.parquet")
nd = h[h.hintset != 0]
t = nd.groupby("benchmark").agg(queries=("query", "nunique"), pairs=("query", "size"),
                                 timeouts=("timed_out", "mean"), same_plan=("same_plan_as_default", "mean"))
t["distinct_plans"] = h.groupby("benchmark").apply(lambda g: g[["dop", "query", "plan_id"]].drop_duplicates().shape[0])
lab = nd.groupby("benchmark").label.value_counts(normalize=True).unstack()
t = t.join(lab)
print("## hbo_bench (non-default hint sets, all dops)")
md(t.round(3))
best = nd[~nd.timed_out].groupby(["benchmark", "dop", "query"]).rel_latency.min()
print("share of (query, dop) whose best hint set is >=1.2x faster:")
md((best <= 1 / 1.2).groupby("benchmark").mean().round(3).to_frame("share"))

# SPQD
inst = pd.read_parquet(O / "spqd/instances.parquet")
cand = pd.read_parquet(O / "spqd/candidates.parquet")
runs = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(str(O / "spqd/runs/*.parquet")))], ignore_index=True)
runs["template"] = runs.template.astype(str)
runs = runs.merge(inst[["template", "instance_id", "default_candidate", "default_latency_ms"]],
                  on=["template", "instance_id"])
nd = runs[runs.candidate != runs.default_candidate]
rel = nd.latency_ms / nd.default_latency_ms
print("## SPQD")
s = {
    "templates": inst.template.nunique(),
    "instances": len(inst),
    "instances_default_timed_out": int(inst.default_timed_out.sum()),
    "candidates_total": len(cand),
    "candidates_per_template_median": cand.groupby("template").size().median(),
    "plan_cover_per_template_median": cand[cand.in_plan_cover].groupby("template").size().median(),
    "executed_cells": len(runs),
    "nondefault_cells": len(nd),
    "nondefault_timed_out": round(nd.timed_out.mean(), 3),
    "nondefault_regression(>=1.2x or timeout)": round(((rel >= 1.2) | nd.timed_out).mean(), 3),
    "nondefault_improvement(<=1/1.2)": round(((rel <= 1 / 1.2) & ~nd.timed_out).mean(), 3),
    "instances_best>=1.2x_faster_than_default": round((inst.rel_default_vs_best >= 1.2).mean(), 3),
}
md(pd.Series(s).to_frame("value"))

# Eraser
e = pd.read_parquet(O / "eraser/eraser_runs.parquet")
nd = e[~e.is_pg_default]
t = nd.groupby(["benchmark", "split"]).agg(queries=("query", "nunique"), nondefault_plans=("query", "size"),
                                           regression=("rel_latency", lambda r: (r >= 1.2).mean()),
                                           improvement=("rel_latency", lambda r: (r <= 1 / 1.2).mean()))
print("## Eraser (Lero candidates vs PostgreSQL default)")
md(t.round(3))

# Lehmann
for f, wl in (("20240103__combined.csv", "JOB"), ("20240103__STACK__combined.csv", "Stack")):
    l = pd.read_csv(O / "lehmann" / f)
    pgm = l[(l.method == "PostgreSQL") & (l.run_type == "regular")].groupby("query_ident").execution_time.median()
    l = l[(l.split == "test") & (l.run_type == "regular")]
    m = l.groupby(["experiment", "method", "query_ident"]).execution_time.median().unstack("method")
    pg = pgm.reindex(m.index.get_level_values("query_ident")).values
    r = m.div(pg, axis=0)
    out = pd.DataFrame({"test_queries": r.notna().sum(), "regress>=1.2x": (r >= 1.2).sum() / r.notna().sum(),
                        "improve>=1.2x": (r <= 1 / 1.2).sum() / r.notna().sum()})
    print(f"## Lehmann et al. {wl}: LQO vs PostgreSQL on test queries (median over runs, all splits)")
    md(out.round(3))
