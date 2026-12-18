# FCA guards for hint-based SQL optimizers

A query optimizer can speed up a query by changing the database's plan, but a poor choice can make it slower. This project tests whether guards based on Formal Concept Analysis (FCA) or gradient-boosted decision trees (GBDT) can filter risky choices while preserving speedups.

The [evaluation](evaluation/) replays recorded openGauss runtimes for 113 Join Order Benchmark queries and 40 Bao sample queries. It refits the guards and uses saved rankings from Bao, HERO and FASTgres, with saved Eraser decisions for Bao. You do not need a database server, notebooks or selector training.

## 1. Get the project

Use Linux with Git, Bash and Python 3.12 with `venv` and pip. The FCA fitting step starts five worker processes using `fork`.

```bash
git clone https://github.com/MeerkatBoss/fca-sql.git
cd fca-sql
git checkout --detach 4d3437267097ec372789b9b1bc033866943e72ab
```

This pins the revision containing the published evaluation. Run all remaining commands from the **repository root** in the same shell.

- **View the published results** by opening `evaluation/results/Selector-guards.html` locally in a browser. No installation is needed.
- **Rebuild the report from saved timings** by completing step 2 and running `python -m evaluation.report10`. This regenerates the HTML and aggregate CSV. Verification also needs the data from step 3.
- **Reproduce the full evaluation** by completing steps 2–4 in order.

## 2. Install the evaluation dependencies

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r evaluation/requirements.txt
python -m pip check
```

If LightGBM fails to load `libgomp.so.1`, install the OpenMP runtime (`libgomp1` on Debian or Ubuntu). In a new shell, return to the repository root and run `source .venv/bin/activate` again.

## 3. Build the benchmark inputs

The clone includes the selector cache in **`results/09/cache/`**. Keep it in place. The three benchmark files under **`datasets/hbo_bench/`** must be generated separately. If you already have them, skip to the input check below.

These commands extract just the HBO-Bench data and matching SQL using the revisions in [the dataset build script](datasets/scripts/reproduce.sh). The other datasets are unnecessary for this evaluation. Downloads go into a temporary directory, and the converted files stay in the repository.

```bash
(
  set -e
  python -m pip install 'py7zr>=0.20'
  work=$(mktemp -d)
  echo "Temporary sources: $work"
  out=datasets/hbo_bench
  mkdir -p "$out"

  git clone https://github.com/zinchse/hbo_bench.git "$work/hbo"
  git -C "$work/hbo" checkout --detach 360ee7a65220cc1850087f7e0579bd35f81ae874
  git clone https://github.com/gregrahn/join-order-benchmark.git "$work/job"
  git -C "$work/job" checkout --detach a39603662e023e449cb2121997a5034df9e02ebf
  git clone https://github.com/learnedsystems/BaoForPostgreSQL.git "$work/bao"
  git -C "$work/bao" checkout --detach 1c15600a6d0a5bf09b08405702889eb1783579ca

  python -m py7zr x "$work/hbo/src/hbo_bench/data/raw/raw_data.7z" "$work/raw"
  python datasets/scripts/hbo_tidy.py "$work/raw" "$out"
  python datasets/scripts/hbo_sql.py "$out/hbo_runs.parquet" \
    "$work/job" "$work/bao/sample_queries" "$out/hbo_queries_sql.csv"
)
```

### Check the inputs

Run this before fitting. It checks all 60 Bao files, four HERO/FASTgres files and three benchmark files. If a cache file is missing, restore the tracked version from the pinned revision. For missing benchmark files, repeat step 3.

```bash
python - <<'PY'
from itertools import product
from pathlib import Path
import pyarrow.parquet as pq

data = Path("datasets/hbo_bench")
cache = Path("results/09/cache")
files = [data / name for name in ("hbo_runs.parquet", "hbo_plans.jsonl.gz", "hbo_queries_sql.csv")]
menus = ("Stock5", "Stock8", "Learned8", "Stock26")
files += [cache / f"bao_{d}_{k}_{m}.parquet"
          for d, k, m in product((1, 16, 64), range(1, 6), menus)]
files += [cache / f"{s}_{split}.parquet"
          for s, split in product(("HERO", "FASTgres"), ("family", "query"))]
missing = [str(p) for p in files if not p.is_file() or not p.stat().st_size]
if missing:
    raise SystemExit("Missing or empty files:\n" + "\n".join(missing))
assert pq.ParquetFile(data / "hbo_runs.parquet").metadata.num_rows == 67200
print("Benchmark and selector cache present")
PY
```

## 4. Refit, replay and verify

The following commands create **`evaluation/results/`** if needed and overwrite generated files there. You can start with an empty output directory. Leave the separate top-level `results/` directory intact.

```bash
(
  set -e
  python -m evaluation.fit10       # Prepare timings and fit FCA for Bao
  python -m evaluation.baselines   # Fit GBDT for Bao
  python -m evaluation.ports       # Fit both guards for HERO and FASTgres
  python -m evaluation.evaluate10  # Replay guard policies on held-out queries
  python -m evaluation.report10    # Aggregate timings and render the report
  python -m evaluation.verify10    # Check timings, references and metrics
)
```

The last line of a successful run should read

```text
111384 timings verified, 728 aggregate rows
```

To compare the regenerated CSVs with the published versions, run the following command. No output means both files match exactly. The verifier checks internal consistency independently of this comparison.

```bash
git diff HEAD -- evaluation/results/policy-times.csv evaluation/results/metrics.csv
```

## Reading the results

All paths in this table are relative to **`evaluation/results/`**.

| File | Contents |
| --- | --- |
| `Selector-guards.html` | Offline report with plots, tables and metric definitions. Select **All Bao guards** for the full Bao comparison. |
| `metrics.csv` | One row per selector, split, degree of parallelism (`dop`), hint menu, mode and policy. |
| `policy-times.csv` | One row per query in each of the 728 configurations. Each configuration covers 153 queries. |
| `times.parquet`, `hits_<dop>_<fold>.parquet`, `probabilities_<dop>.parquet` | Intermediate timings, FCA decisions and GBDT predictions used to replay Bao. |
| `HERO_<split>.parquet`, `FASTgres_<split>.parquet` | Intermediate decisions for each selector and split. These share filenames with cache inputs in a different directory. |

Compare policies within the same selector, split, parallelism and menu. The **family** split holds out related queries together. The **query** split can leave related queries in training. **Selector** mode follows the policy's choice. **Oracle** mode uses recorded times to pick the fastest eligible option, including the default.

In `policy-times.csv`, compare `seconds` with `default_s` (database default), `bare_s` (unguarded selector) and `oracle_s` (best ranked option or default). Mask zero selects the default. A timeout counts as twice the default runtime. See [evaluation/README.md](evaluation/README.md) for additional column definitions and limitations.
