# Regression guards by selector

Open `evaluation/results/Selector-guards.html` in a browser to read the included report offline. The **All Bao guards** view contains the long comparison. The first expandable section gives the metric formulas.

## Inputs

Use the original repository snapshot containing the following files.

- `fcahbo/features/fca_attrs.py` and `fcahbo/features/tabular.py`
- `datasets/hbo_bench/{hbo_runs.parquet,hbo_plans.jsonl.gz,hbo_queries_sql.csv}`
- `results/09/cache/` with 60 Bao/Eraser shards and the four HERO and FASTgres family and query ranking files

The evaluation refits FCA and GBDT. It replays the archived selector rankings and paired Bao/Eraser decisions. Training the selectors and Eraser is outside this procedure. The original extraction code is in `reproduce-09/port_eval.py`.

## Environment

Tested on Linux with Python 3.12. The FCA fitting step uses five forked workers.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r evaluation/requirements.txt
python -m pip check
```

## Full reproduction

The following commands work with an empty `evaluation/results/` directory. They overwrite generated results there and leave the repository inputs untouched.

```sh
python -m evaluation.fit10
python -m evaluation.baselines
python -m evaluation.ports
python -m evaluation.evaluate10
python -m evaluation.report10
python -m evaluation.verify10
```

The first three commands fit Bao's FCA guards, Bao's GBDT guards and both guard families for HERO and FASTgres. They write intermediate Parquet files. The fourth command replays all policies. The fifth generates the aggregate CSV and HTML from the per-query CSV. The last checks selected times, defaults, timeouts, selector references and both versions of removed regression and kept benefit.

Expected final output is `111384 timings verified, 728 aggregate rows`.

## Report-only reproduction

With the environment active and the supplied `policy-times.csv` in place, these commands rebuild and check the report without fitting any guards.

```sh
python -m evaluation.report10
python -m evaluation.verify10
```

## Outputs

All outputs live in `evaluation/results/`.

| File | Contents |
| --- | --- |
| `policy-times.csv` | 111,384 per-query decisions, including the bare selector and oracle references |
| `metrics.csv` | 728 aggregate rows used in the report |
| `Selector-guards.html` | Interactive tables, charts and mathematical definitions |
| `*.parquet` | Intermediate files created during the full run |

## Raw data

Group policy-times.csv by selector, split, dop, menu, mode and policy. Each group has 153 unique queries. Keep different selectors and holdouts separate. Fold identifies the held-out partition. Mask is the selected integer hint mask, with zero denoting default. Ranked counts the original ranking entries, while allowed counts eligible distinct masks including default. Timeout flags a selected timeout. Times are in seconds.

| Column | Meaning |
| --- | --- |
| seconds | Selected execution time with timeouts charged twice default |
| default_s | Same query and DOP with mask zero |
| bare_s | First ranked choice or default for an empty ranking |
| oracle_s | Minimum over ranked arms and default |

Selector mode follows each policy. Oracle mode takes the fastest eligible arm. Equivalent eligibility sets from fallback and pre-screening are represented once. The native oracle covers the returned ranking plus default. A blank aggregate denotes an undefined ratio or empty loss set. Missing Eraser combinations have no synthetic observations.

## Scope

Only Bao has paired Eraser results. The archived HERO and FASTgres rankings lack the training and default scores required by `EraserGuard._plans` in `fcahbo/ports/eraser.py`.

The three FCA settings were chosen retrospectively on Bao and then held fixed. The eight-rule budget is exploratory. The query split can expose related templates in training. The family split is the stricter test. In particular, HERO always falls back on that split. Neither of its benefit or regression ratios is defined there.
