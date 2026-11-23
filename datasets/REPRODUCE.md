# Reproducing the dataset packages

These steps rebuild `lqo_guardrail_datasets_core.zip` and `spqd_tidy.zip` from the original public sources.

## Requirements

| Item | Value |
| --- | --- |
| Tools | `git`, `curl`, `unzip`, `tar`, `zip`, `bash` |
| Python | ≥ 3.10 (tested with 3.13), packages in `scripts/requirements.txt` |
| Disk | ~16 GB peak, ~1.5 GB after the SPQD zip is removed |
| Network | ~10.5 GB of downloads (SPQD 2.7 GB, Eraser 7.5 GB, repositories ~0.3 GB) |
| Time | ~20–30 min, mostly downloads and the SPQD conversion (~8 min on 2 cores) |
| RAM | ~3 GB (largest single input is a 400 MB SPQD JSON file) |

## One command

```bash
unzip lqo_guardrail_datasets_core.zip -d lqo && cd lqo
pip install -r scripts/requirements.txt
bash scripts/reproduce.sh ./lqo_data
```

- Output: `lqo_data/lqo_guardrail_datasets_core.zip`, `lqo_data/spqd_tidy.zip`, tables in `lqo_data/out/`, sources in `lqo_data/raw/`.
- Every step is skipped if its output exists, so a failed run can be restarted with the same command.
- `KEEP_ARCHIVES=1 bash scripts/reproduce.sh ...` keeps the 2.7 GB SPQD zip.

## Sources

| Source | Location | Pinned version | Used for |
| --- | --- | --- | --- |
| hbo_bench (HERO) | https://github.com/zinchse/hbo_bench, file `src/hbo_bench/data/raw/raw_data.7z` | commit `360ee7a` | `hbo_bench/` tables |
| SPQD (Kepler) | https://storage.googleapis.com/gresearch/stack_parametric_query_dataset/stack_parametric_query_dataset.zip (linked from https://github.com/google/kepler) | zip as of 2026-11-17; Kepler commit `5025068` | `spqd/` tables |
| Eraser data | https://github.com/duoyw/Eraser/releases, assets `Eraser_Data_aa` (v1.1), `_ab` (v1.2), `_ac` (v1.3), `_ad` (v1.4) | releases v1.1–v1.4; source commit `c89b3f2` | `eraser/` tables |
| Lehmann et al. | https://github.com/edualc/lqo_ml_perspective, `experiment_logs/*.csv` and `bao/queries/*__*/` | commit `3dc0d08` | `lehmann/` files |
| JOB SQL | https://github.com/gregrahn/join-order-benchmark | commit `a396036` | `hbo_queries_sql.csv` (JOB) |
| SQ SQL | https://github.com/learnedsystems/BaoForPostgreSQL, `sample_queries/` | commit `1c15600` | `hbo_queries_sql.csv` (SQ) |

## What the script does

1. **Clones** the six repositories and checks out the pinned commits.
2. **hbo_bench:** unpacks `raw_data.7z` into 9 JSON files (`dop{1,16,64}/{JOB,sample_queries,tpch_10gb}.json`).
3. **SPQD:** downloads the zip and extracts only `execution_data/`, the template metadata JSON and the licence.
    - `training_metadata/` (6.3 GB of column statistics for Kepler's featurization) is not used by any table.
4. **Eraser:** streams the four release parts into `tar`; the outer tar holds `Data.tar`, which is piped into a second `tar`.
    - Only PostgreSQL data files are kept; `Data/Spark`, `Data/Model` (trained models) and `Data/Cache` are excluded.
5. **Converts** with the scripts below.
6. **Writes** `stats.md` with all statistics quoted in `README.md`.
7. **Packs** the two zips.

## Scripts

| Script | Input | Output | Logic |
| --- | --- | --- | --- |
| `hbo_tidy.py` | hbo_bench raw JSON | `hbo_runs.parquet`, `hbo_plans.jsonl.gz` | One row per (benchmark, dop, query, hint set); plan matched to its EXPLAIN ANALYZE through the serialized EXPLAIN JSON, as in hbo_bench's `process_raw_data.py`; labels at the 1.2× threshold |
| `hbo_sql.py` | `hbo_runs.parquet`, JOB and SQ `.sql` folders | `hbo_queries_sql.csv` | Matches query names to file names |
| `spqd_tidy.py` | extracted SPQD | `runs/<template>.parquet`, `instances.parquet`, `candidates.parquet` | Drops skipped cells; latency = median of 3 runs, or max recorded value if any run timed out (Kepler `DatabaseSimulator` rule) |
| `eraser_tidy.py` | Eraser `Data/` | `eraser_runs.parquet`, `eraser_plans.jsonl.gz`, `eraser_train_queries_sql.csv` | Splits each line on `#####`; plan 0 is the PostgreSQL default (as in Eraser's `lero_test.py`) |
| `lehmann_splits.py` | lqo_ml_perspective repo | `lehmann_splits.csv` | Lists `bao/queries/<workload>__<split>/{train,test}/*.sql` |
| `profile.py` | all `out/` tables | `stats.md` | Summary tables in README.md |
| `reproduce.sh` | — | both zips | Runs all steps above |

## Verification

- On 2026-11-17 the script was run from scratch in an empty directory (all sources re-downloaded) and took 15 minutes.
- All 98 output tables (Parquet compared by content, `.jsonl.gz` by uncompressed bytes, CSV byte for byte) were identical to the delivered ones, and so was `stats.md`.
- Upstream files can change: the SPQD zip and Eraser release assets are not versioned by hash, so compare `stats.md` with `README.md` after a rebuild.
