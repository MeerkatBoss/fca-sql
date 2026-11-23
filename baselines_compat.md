# Baseline implementations vs. the re-packed datasets

Checked 2026-11-17 against `lqo_guardrail_datasets_core.zip` / `spqd_tidy.zip` (see `datasets/README.md`). Downloaded code was read, not executed. Featurizer coverage was measured by re-implementing the acceptance rules on the hbo_bench raw plans.

Paths under `datasets/lqo_data/raw/` exist only after running `cd datasets && bash scripts/reproduce.sh ./lqo_data`.

## Repositories

| System | Repository | Commit | What is there |
| --- | --- | --- | --- |
| Bao | [learnedsystems/BaoForPostgreSQL](https://github.com/learnedsystems/BaoForPostgreSQL) | `1c15600` | PG extension + Python server; TCNN in `bao_server/{featurize,model,net}.py` |
| btcnn | [handdl/btcnn](https://github.com/handdl/btcnn) | `23b4b4b` | Binary-tree conv layers only; no plan featurizer |
| HERO | [zinchse/hero](https://github.com/zinchse/hero) + [zinchse/hbo_bench](https://github.com/zinchse/hbo_bench) | `9d267c1`, `360ee7a` | Predictor, graph storage, local search, emulation notebooks; `hbo_bench.Oracle` reads the raw JSON |
| FASTgres | [db-tu-dresden/FASTgres-PVLDBv16](https://github.com/db-tu-dresden/FASTgres-PVLDBv16) | `318d740` | Labeling, featurization, per-context GBDT, offline evaluation from a label archive |
| Kepler | [google/kepler](https://github.com/google/kepler) | `5025068` | SNGP/multihead models, `DatabaseSimulator` over SPQD |
| Eraser | [duoyw/Eraser](https://github.com/duoyw/Eraser) | `c89b3f2` | Eraser (`RegressionFramework/`) plus Lero, HyperQO, PerfGuard baselines |

## Compatibility matrix

| System | hbo_bench | SPQD | Eraser data |
| --- | --- | --- | --- |
| Bao TCNN | Small adapter; rejects 1.8 % JOB and 14.2 % TPC-H plans | No (no plans) | Native PG JSON |
| HERO | Native on JOB/SQ; TPC-H needs 4 extra operators | No (no plans) | Large adapter, predictor part only |
| FASTgres | Adapter + IMDb column statistics; JOB/SQ only | Not applicable | Not applicable |
| Kepler | Not applicable | Native, but from raw files + `training_metadata` | Not applicable |
| Eraser | Adapter + IMDb statistics/cache | No (no plans) | Native, but needs `Data/Model` and `Data/Cache` |

## Details

### Bao (TCNN from `bao_server`)
- `TreeBuilder` accepts only joins with 2 children, the 4 scan leaves, and 1-child pass-through nodes.
- openGauss EXPLAIN uses the same keys (`Node Type`, `Total Cost`, `Plan Rows`, `Plans`), so hbo_bench plans load directly.
- Rejected plans: JOB 768 / 43,392 (1.8 %), SQ 0, TPC-H 1,200 / 8,448 (14.2 %); fix by treating `Result`, `BitmapOr` and similar nodes as transparent or as leaves.
- The online part (extension, Thompson sampling) needs a live PG and is not usable offline.

### HERO / btcnn
- `hbo_bench.vectorization.ALL_OPERATIONS` is hard-coded "for JOB and sample_queries".
- TPC-H: 2,782 / 8,448 plans (32.9 %) contain unknown operators `Limit`, `Subquery Scan`, `Unique`, `BitmapOr`; adding them to the list is enough.
- HERO reads `raw/dop*/…json` through `Oracle`, which `reproduce.sh` keeps in `datasets/lqo_data/raw/`.
- Eraser data would need conversion to the hbo raw schema, and HERO's local search over 7-bit hint masks has no meaning for Lero candidates.

### FASTgres
- Label archive format: `{query.sql: {"<hint int>": seconds, ..., "opt": best int}}`; timed-out hint sets are simply absent.
- Hint encoding differs: 6 hints, bit = enabled, order hash, merge, nestloop, indexscan, seqscan, indexonlyscan (63 = default).
    - hbo_bench has 7 hints with bit = disabled; keep the 64 hint sets with bitmap enabled and remap bits.
- Featurization needs per-column min/max and label encoders from a live DB (`update_db_info.py`); the repo ships only `db_type_dict.json` and `wildcard_dict.json` for IMDb.
    - Compute them once from the IMDb data (a local PG used for statistics only, or the CSVs with pandas).
- Reads `.sql` files from a folder; write them from `hbo_queries_sql.csv`; JOB names (`1a.sql`) match.
- TPC-H support is disabled in the code, and TPC-H SQL is not in the dataset.
- Run each dop as a separate workload; with `-cqd False` no query is executed.

### Kepler
- Consumes the original `execution_data/results/<q>/execution_output/*.json`, `stack_query_templates_with_metadata.json` and `--vocab_data_dir training_metadata`, not the Parquet tables.
- The first two are kept in `datasets/lqo_data/raw/spqd`; `training_metadata` (6.3 GB, per-column `distinct_values` files) was excluded and must be fetched, ideally only for the columns of the evaluated templates.
- SPQD has no EXPLAIN plans, so Kepler's features are parameter values only.

### Eraser
- Input lines `qid#####plan1#####…` are in `datasets/lqo_data/raw/eraser`; plan JSON is standard PG with `Execution Time`.
- Needs the LQO model's prediction per plan (`predict`, pairwise-accuracy `metric`); for Lero these come from `Data/Model`.
- Column statistics and shifted-SQL plans are read from `Data/Cache` or queried from a live PG.
- `reproduce.sh` excluded `Data/Model` and `Data/Cache`; re-extract them to run the published experiments.
- On hbo_bench: attach our selector's predictions, rename `Total Runtime` → `Execution Time`, and provide IMDb statistics for the shifted-plan stage.
- Python 3.8 per its README; Kepler needs TensorFlow (tested on 3.10); use separate environments.

### Lehmann et al. LQOs (Bao, Balsa, Neo, LEON, HybridQO)
- Their implementations need a live PostgreSQL; only the logged runtimes and splits are usable here.
