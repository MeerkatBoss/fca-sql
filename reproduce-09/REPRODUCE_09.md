# Reproduce the port comparison

## Read or rerun the analysis

Open `09_lqo_evaluation.ipynb` in the extracted project root. Its outputs are embedded. For a fresh analysis from the packaged rankings and verdicts, install the main dependencies and run all cells.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab
```

The notebook reads `datasets/hbo_bench` and `results/09/cache`. It validates case coverage, arm eligibility, outcomes and rule extents and rebuilds all CSV tables and figures. It does not import the upstream model code during analysis. After running the notebook, use `python verify_09.py` for an independent comparison with the archive’s GuardedPolicy and direct enumeration of all four ceilings. A full retrain is optional. Notebook 08 retains the original GBDT experiment on JOB, SQ and TPC-H with expanded table definitions. Notebook 09 uses JOB and SQ only.

## Regenerate upstream predictions

The original archive holds adapters. The separate repositories and the processed HERO data are downloaded only for refitting. Use a fresh Python 3.12 environment. The run used PyTorch 2.15.0 CPU, scikit-learn 1.8.0, LightGBM 4.7.0, Caspailleur 0.2.2, sqlglot 30.40.0, pandas 2.2.3 and NumPy 2.3.5. The split uses the same generation order as notebook 08. Pin the numerical libraries for comparability.

```bash
python -m pip install -r requirements.txt numpy==2.3.5 pandas==2.2.3 scikit-learn==1.8.0 lightgbm==4.7.0 caspailleur==0.2.2 sqlglot==30.40.0
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0
python -m pip install -r requirements-ports.txt pytest
python setup_09.py
export PYTHONHASHSEED=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q tests
python port_eval.py HERO --fresh
python port_eval.py FASTgres --fresh
for d in 1 16 64
do
    python port_eval.py bao --dop "$d" --fresh
    python port_eval.py baselines --dop "$d" --fresh
    python port_eval.py fca --dop "$d" --fresh
done
```

Run the notebook again after the commands. Omit `--fresh` to resume interrupted refits, which skip existing shards. Use `--fresh` after changing inputs or settings. Training is CPU intensive. The three DOPs can run in separate processes. Bao uses a single seed, so the results do not quantify uncertainty across model fits. Different numerical libraries, hardware and feature tie order can affect outcomes.

The downloader reads the exact commits in `scripts/setup_ports.sh`, checks each GitHub archive's revision and processes HERO's JOB and SQ data. Existing source paths are skipped. The tested revisions are Bao 1c15600, HERO 9d267c1, hbo_bench 856f1b2, btcnn 43ed42c, FASTgres 318d740 and Eraser c89b3f2.

## FASTgres inputs

`results/09/imdb_stats.json` contains the numeric ranges, wildcard counts, vocabulary sizes and exact frequency ranks needed by this workload. Counts use the full underlying table. Only values referenced by the queries need stored ranks. The statistics use the [JOB Parquet distribution](https://huggingface.co/datasets/liangyc/job/tree/51a5d2387a6a63ebbf80fde95d2db597edf345e5/data). To rebuild them, download the data directory as individual Parquet tables and run the following commands from the project root.

```bash
python -m pip install duckdb==2.0.1
python build_imdb_stats.py /path/to/data
```

The upstream encoder orders by ascending frequency. For equal counts the extraction uses deterministic lexical order because the original SQL does not define a secondary sort. SQ's quoted integer ID lists are rewritten as equivalent equalities for FASTgres. Its parser skips OR features. FASTgres is evaluated with critical-query detection disabled. Its family and query runs use the archive's adapter with native prediction as the tie breaker. All 306 predictions agree with the source model, including fallback on unseen contexts. The HERO adapter is also checked against the native prediction on both splits.

## FCA computation and attribution

`guard_eval.py` calls the archive's FcaGuard. Strict, rate and lazy decisions share the same fitted hypotheses. Only the fallback changes. The cost-sensitive guard has separate training blocks. For support 3 and minimum stability 1, every frequent closed extent qualifies because every strict subextent loses at least one object. To shorten the refit, the runner uses the project's direct intersection enumerator for this step. It checks set equality with Caspailleur on the first strict and cost blocks. Pass `--native-miner` together with `--fresh` to use gSofia throughout. No mining or training code in the package was replaced. The only temporary data reduction is a copy of the default-plan catalogue for FCA feature extraction.

Rule IDs are specific to one fold, DOP and hint mask. For pure rules, overlapping hits have multiple rule rows. The source totals count each proposed query–DOP–mask once per source. Only blocking exceptions are credited in the cost model. A constant veto with no matching exception is identified separately. A short generator has the same training extent as its full intent. Only the full intent is used on held-out data.

## Output dictionary

All tables and figures for this comparison are under `results/09`. The two independent split protocols are never added together. The same query appears under different selectors and guards. Select one policy and one protocol before summing.

| File | Unit of observation |
|---|---|
| `bao_pooled.csv` | Bao portfolio and guard across all fixed DOPs |
| `by_dop.csv`, `by_benchmark_dop.csv` | Protocol, selector, DOP and guard, optionally benchmark |
| `vs_eraser.csv` | Paired FCA advantage over native Eraser with 95% family bootstrap limits |
| `without_30c.csv` | Case speedup summaries with and without query 30c at scoring time |
| `serial.csv` | Bao execution with all arms planned serially |
| `abstentions.csv` | Effect of blocking instead of allowing ambiguous strict decisions |
| `scatter.csv`, `scatter_common.csv` | Marker coordinates by protocol, selector and guard, with a separate common DOP 64 table |
| `decisions.parquet` | One held-out query, protocol, selector, DOP and guard |
| `rule_catalogue.csv`, `rule_hits.csv` | One fitted rule or a matching held-out proposal, with complete intent |
| `rule_sources.csv`, `rule_examples.csv` | Deduplicated coverage by reason and inspected leading rules |
| `partial_rule_hits.csv`, `partial_rule_examples.csv` | Hits and leading rules for HERO and FASTgres under query holdout |
| `cache/` | Fold-specific selector rankings, Eraser choices, FCA evidence and baseline decisions |

The suffixes `_s`, `_n`, `_pct` and `_x` mean seconds, counts, percentages and factors. Empty percentages have zero denominator. In the performance tables, `max` means the unrestricted 128-mask comparator. In the scatter table it means a maximum over cases.

| Fields | Definition |
|---|---|
| `default_s`, `bare_s`, `time_s` | Sum of default, unguarded and evaluated execution times. The serial table includes planning. |
| `speed_x`, `gm_x`, `p95_s`, `timeout_n` | Ratio of totals, geometric mean of case speedups, 95th percentile of case time and number of charged timeouts. |
| `same_s`, `max_s`, `same_pct`, `max_pct` | Same-arm and 128-mask oracle times and percentages of their saved seconds captured by the actual policy. |
| `go_s`, `go_same_pct`, `go_max_pct` | Best non-vetoed time, its same-arm capture and 128-mask capture. Eraser permits only the native winner. |
| `go_default_s`, `offered_s` | Add an unconditional default option, or limit eligible candidates to emitted masks and an allowed default. |
| `blocked_pct`, `mask_excess_pct` | Share of severe candidate masks denied and share of all candidate excess removed. Includes multiple masks per query. |
| `before_n`, `stop_n`, `new_n`, `after_n`, `stop_pct` | Counts of severe bare regressions, fully prevented severe cases, newly severe cases, severe outcomes and the fraction stopped in percent. |
| `severe_s`, `severe_pct`, `median_pct`, `largest_s` | Original excess for stopped severe cases, its share of bare severe excess, median slowdown relative to default and largest original excess. |
| `mean_s`, `mean_pct`, `largest_pct` | Mean and maximum original severity over stopped severe cases, in seconds or percent of own default |
| `slow_stop_n`, `removed_s`, `removed_pct`, `lost_s`, `net_s` | Count of any slowdowns eliminated, signed decrease in total excess, percentage of bare excess, lost positive benefit and time saved against bare. |
| `confirm_s`, `confirm_n` | Execution time and number of severe outcomes when a rejected first choice always returns to default. |
| `policy`, `oracle` coordinate prefixes | Realized choices versus filtered ceilings. Horizontal relative is default/selected, horizontal absolute is seconds saved. Vertical relative is excess removed as a percentage of default, vertical absolute is seconds. Oracle prevention is measured over candidate masks. |

In `decisions.parquet`, `top`, `chosen`, `veto_arm`, `eraser` and `eraser_s1` are integer mask IDs. `effective_ms` and `bare` are the unguarded cost. `default_ms`, `exec_ms`, `confirm`, `same`, `best128`, `rank_oracle`, `oracle`, `with_default` and `offered_oracle` are also milliseconds. `mask_excess`, `mask_removed` and `over` are milliseconds. `mask_mean_abs` and `mask_max_abs` are seconds and the corresponding `rel` fields are percentages. `before20`, `after20`, `new20`, `prevented20`, `timed_out` and `timeout_final` are boolean. `plans` and `skipped` are Bao training counts repeated per query. Mask-level verdicts and matching positive and negative intents are preserved in the FCA cache.
