# Datasets for "Concept-Based Guard Rails and Regression Signatures for Hint-Based Query Optimization"

Prepared 2026-11-17. All tables are derived from the public releases listed below. Sources, pinned versions and the one-command rebuild (`scripts/reproduce.sh`) are in `REPRODUCE.md`. `stats.md` holds the raw output of `scripts/profile.py`.

## Abbreviations

| Term | Meaning |
| --- | --- |
| LQO | Learned query optimizer |
| HBO | Hint-based optimization (choosing optimizer switches per query) |
| dop | Degree of parallelism (openGauss query parallelism setting) |
| JOB / SQ | Join Order Benchmark (113 queries on IMDb) / Bao "sample queries" (40 JOB-derived queries) |
| SPQD | Stack Parametric Query Dataset (Kepler) |
| RCE | Row Count Evolution, Kepler's candidate-plan generator |
| STATS | STATS-CEB benchmark on the Stack Exchange "stats" dump |

## Overview

| Dataset | Source | DBMS | Unit of choice | Size | Role in project |
| --- | --- | --- | --- | --- | --- |
| hbo_bench | [zinchse/hbo_bench](https://github.com/zinchse/hbo_bench) (HERO) | openGauss | 128 operator hint sets × dop {1,16,64} | 175 queries, 67,200 runs | Primary: Contexts 1 and 2 |
| SPQD | [google/kepler](https://github.com/google/kepler) | PostgreSQL 13 + pg_hint_plan | RCE candidate plans (median 100 per template) | 87 templates, 4.29 M instances, 38.4 M executed cells | Parametric / second-DBMS check |
| Eraser | [duoyw/Eraser](https://github.com/duoyw/Eraser) release v1.1–1.4 | PostgreSQL | Lero candidate plans (cardinality-scaled) | JOB/STATS/TPC-H, 12,520 plans with EXPLAIN ANALYZE | Comparison with Eraser on the same candidates |
| Lehmann et al. | [edualc/lqo_ml_perspective](https://github.com/edualc/lqo_ml_perspective) | PostgreSQL | Whole LQO (Bao, Balsa, Neo, LEON, HybridQO) | Per-query runtimes, fixed splits | Train/test splits; real LQO regression rates |

## Files and schemas

### hbo_bench/

- `hbo_runs.parquet`: one row per (benchmark, dop, query, hintset).
    - `hintset` 0–127; `off_<op>` = operator disabled (bit 6 = nestloop … bit 0 = seqscan); 0 = default plan.
    - `plan_id`: hash of the EXPLAIN JSON; many hint sets share a plan.
    - `planning_ms` (integer, from `hs_to_planning_time`), `est_total_cost`, `est_rows` from EXPLAIN.
    - `exec_ms`: EXPLAIN ANALYZE `Total Runtime`; null when `timed_out`. The upstream README gives the timeout as 2× the default latency, but 10.7 % of finished non-default runs exceed 2× (mostly for defaults under 100 ms), so treat 2× as a nominal lower bound for timeouts, not an upper bound for finished runs.
    - `rel_latency` = exec_ms / default_exec_ms; `label` ∈ {regression (≥1.2× or timeout), improvement (≤1/1.2), safe}.
- `hbo_plans.jsonl.gz`: one line per distinct (benchmark, dop, query, plan_id) with `explain` and `explain_analyze` JSON.
- `hbo_queries_sql.csv`: SQL text for JOB and SQ (from gregrahn/join-order-benchmark and BaoForPostgreSQL). TPC-H text is not included in the release.

### spqd/

- `runs/<template>.parquet`: executed (instance, candidate) cells; skipped cells dropped.
    - `latency_ms`: median of 3 repetitions; if any repetition timed out, the maximum recorded value and `timed_out=True` (lower bound, Kepler `DatabaseSimulator` rule).
- `instances.parquet`: per instance: `params` (`####`-separated binding), `default_candidate` (plan PostgreSQL picks), `default_latency_ms`, `best_candidate`, `best_latency_ms`, `rel_default_vs_best`, `timeout_ms`.
    - 101 instances have `default_timed_out=True` and no candidate data (Kepler also ignores them).
- `candidates.parquet`: pg_hint_plan hint string per candidate, its RCE `source` (`Rows(...)` perturbation or `default`), `in_plan_cover`.
- Templates' SQL and parameter metadata: `stack_query_templates_with_metadata.json` in the original archive (not copied).

### eraser/

- `eraser_runs.parquet`: one row per plan; `candidate` 0 is the PostgreSQL default, others are Lero candidates.
    - `split`: `test` = `<bench>_test` files; `train` = `lero_<bench>4.log.training` (100 % of training data; files 1–3 are subsets).
    - `rel_latency` = exec_ms / default plan exec_ms.
    - `instance`: occurrence number of a repeated query id (stats-train has 37 repeated ids); key = (benchmark, split, query, instance, candidate).
- `eraser_plans.jsonl.gz`: full EXPLAIN ANALYZE JSON per plan.
- `eraser_train_queries_sql.csv`: SQL for the training queries (test SQL is not in the release).

### lehmann/

- `20240103__combined.csv` (JOB), `20240103__STACK__combined.csv`: per (method, experiment, query, run) planning, inference and execution time.
- `lehmann_splits.csv`: train/test membership for 9 JOB and 3 Stack splits; all 113 JOB names match hbo_bench JOB names.

## Key statistics

### hbo_bench (non-default hint sets, all dops)

| Benchmark | Queries | Pairs | Timeout | Same plan as default | Distinct plans | Improvement | Regression | Safe |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| JOB | 113 | 43,053 | 31.1 % | 7.4 % | 12,306 | 10.6 % | 54.8 % | 34.6 % |
| SQ | 40 | 15,240 | 30.9 % | 2.7 % | 6,355 | 17.9 % | 55.2 % | 26.9 % |
| TPC-H | 22 | 8,382 | 33.7 % | 15.0 % | 1,285 | 6.7 % | 53.7 % | 39.7 % |

- Share of (query, dop) whose best hint set is ≥1.2× faster than default: JOB 47.8 %, SQ 63.3 %, TPC-H 24.2 %.

### SPQD

- Non-default executed cells: 25.7 % timed out, 40.7 % regress (≥1.2× or timeout), 24.7 % improve.
- 55.4 % of instances have a candidate ≥1.2× faster than the default plan.
- Only plan-cover candidates (median 9 per template) plus the default are executed for most instances.

### Eraser (non-default Lero candidates)

| Benchmark | Split | Queries | Plans | Regression | Improvement |
| --- | --- | --- | --- | --- | --- |
| JOB | test | 113 | 1,095 | 41.1 % | 13.6 % |
| JOB | train | 1,000 | 4,533 | 46.1 % | 6.8 % |
| STATS | test | 141 | 772 | 30.4 % | 17.2 % |
| STATS | train | 855 | 1,652 | 34.1 % | 24.6 % |
| TPC-H | test | 140 | 212 | 9.9 % | 17.5 % |
| TPC-H | train | 700 | 1,162 | 15.7 % | 16.8 % |

### Lehmann et al. (LQO vs PostgreSQL on test queries, median over runs, all splits pooled)

| Method | JOB regress ≥1.2× | JOB improve ≥1.2× | Stack regress ≥1.2× | Stack improve ≥1.2× |
| --- | --- | --- | --- | --- |
| Bao | 20.3 % | 12.8 % | 18.0 % | 11.5 % |
| HybridQO | 11.6 % | 16.7 % | 14.8 % | 13.1 % |
| LEON | 45.5 % | 35.2 % | 44.3 % | 4.9 % |
| Neo | 48.5 % | 21.5 % | 85.2 % | 4.9 % |
| Balsa | 85.4 % | 9.4 % | 100 % | 0 % |

- Computed from execution time only, against the PostgreSQL `regular` runs; not cross-checked against the paper's figures.

## Caveats

- Finished runs can exceed 2× default (up to ~16,700× for sub-millisecond defaults); relative latencies of very short queries are extreme, so report workload totals alongside per-query ratios.
- hbo_bench timeouts hide exact latency; treat them as "regression" only.
- SPQD timeouts are lower bounds; the first repetition sometimes has a higher timeout than later ones.
- Eraser candidates come from Lero's cardinality scaling, not operator hints; Context 1 hint attributes become "candidate id / scaling" attributes there.
- Stats-train has 963 distinct query ids for 1,000 lines; tables key them by `instance`.
