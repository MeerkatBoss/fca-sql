#!/usr/bin/env bash
# Rebuild lqo_guardrail_datasets_core.zip and spqd_tidy.zip from the original public sources.
#
# Usage:   bash reproduce.sh [WORK_DIR]          (default WORK_DIR=./lqo_data)
# Needs:   git, curl, unzip, tar, zip, Python >= 3.10 with requirements.txt installed.
# Disk:    ~16 GB peak (SPQD zip 2.7 GB + 11 GB extracted subset); ~1.5 GB after cleanup.
# Time:    ~20-30 min (dominated by the 2.7 GB + 7.5 GB downloads and SPQD conversion).
# Each step is skipped if its output already exists, so the script can be re-run after a failure.
set -euo pipefail

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORK="$(mkdir -p "${1:-./lqo_data}" && cd "${1:-./lqo_data}" && pwd)"
RAW="$WORK/raw"; OUT="$WORK/out"
KEEP_ARCHIVES="${KEEP_ARCHIVES:-0}"   # 1 = keep spqd.zip after extraction
PY="${PYTHON:-python3} -I"
mkdir -p "$RAW" "$OUT"/{hbo_bench,spqd,eraser,lehmann}

clone() {  # clone <github owner/repo> <dir> <commit>
  [ -d "$2/.git" ] && return
  git clone -q "https://github.com/$1" "$2"
  git -C "$2" checkout -q "$3"
}

echo "== 1. Repositories (pinned commits used on 2026-11-17)"
clone zinchse/hbo_bench                 "$RAW/hbo_bench"           360ee7a65220cc1850087f7e0579bd35f81ae874
clone google/kepler                     "$RAW/kepler"              502506874960a81f50420184c6ab262a8b51a39d
clone edualc/lqo_ml_perspective         "$RAW/lqo_ml_perspective"  3dc0d0812967bb9bff3c952884172b293fa20030
clone gregrahn/join-order-benchmark     "$RAW/join-order-benchmark" a39603662e023e449cb2121997a5034df9e02ebf
clone learnedsystems/BaoForPostgreSQL   "$RAW/BaoForPostgreSQL"    1c15600a6d0a5bf09b08405702889eb1783579ca
# Eraser source is not needed for the tables (data comes from its releases); clone for reference:
clone duoyw/Eraser                      "$RAW/Eraser"              c89b3f241f125936bf3f5f66b3f808555210285c

echo "== 2. hbo_bench: unpack raw_data.7z"
if [ ! -d "$RAW/hbo_raw/dop1" ]; then
  $PY -c "import py7zr,sys; py7zr.SevenZipFile(sys.argv[1]).extractall(sys.argv[2])" \
      "$RAW/hbo_bench/src/hbo_bench/data/raw/raw_data.7z" "$RAW/hbo_raw"
fi

echo "== 3. SPQD: download 2.7 GB zip, extract execution data and templates (skip 6.3 GB training_metadata)"
SPQD="$RAW/spqd/stack_parametric_query_dataset"
if [ ! -d "$SPQD/execution_data/results" ]; then
  mkdir -p "$RAW/spqd"
  [ -f "$RAW/spqd/spqd.zip" ] || curl -fL --progress-bar -o "$RAW/spqd/spqd.zip" \
    https://storage.googleapis.com/gresearch/stack_parametric_query_dataset/stack_parametric_query_dataset.zip
  unzip -q "$RAW/spqd/spqd.zip" -d "$RAW/spqd" \
    'stack_parametric_query_dataset/execution_data/*' \
    'stack_parametric_query_dataset/stack_query_templates_with_metadata.json' \
    'stack_parametric_query_dataset/LICENSE.txt'
  [ "$KEEP_ARCHIVES" = 1 ] || rm -f "$RAW/spqd/spqd.zip"
fi

echo "== 4. Eraser: stream release parts v1.1-v1.4 (7.5 GB), keep only PostgreSQL data files"
# The four parts concatenate into a tar that contains Data.tar; the inner tar is piped
# straight into a second tar, so nothing large is written to disk.
if [ ! -f "$RAW/eraser/Data/job_test" ]; then
  mkdir -p "$RAW/eraser"
  for p in v1.1/Eraser_Data_aa v1.2/Eraser_Data_ab v1.3/Eraser_Data_ac v1.4/Eraser_Data_ad; do
    curl -fsSL "https://github.com/duoyw/Eraser/releases/download/$p"
  done | tar -xOf - Data.tar \
       | tar -x -C "$RAW/eraser" --exclude='Data/Spark' --exclude='Data/Model' --exclude='Data/Cache'
fi

echo "== 5. Convert"
[ -f "$OUT/hbo_bench/hbo_runs.parquet" ] || $PY "$SCRIPTS/hbo_tidy.py" "$RAW/hbo_raw" "$OUT/hbo_bench"
$PY "$SCRIPTS/hbo_sql.py" "$OUT/hbo_bench/hbo_runs.parquet" "$RAW/join-order-benchmark" \
    "$RAW/BaoForPostgreSQL/sample_queries" "$OUT/hbo_bench/hbo_queries_sql.csv"
[ -f "$OUT/spqd/instances.parquet" ] || $PY "$SCRIPTS/spqd_tidy.py" "$SPQD" "$OUT/spqd"
$PY "$SCRIPTS/eraser_tidy.py" "$RAW/eraser/Data" "$OUT/eraser"
cp "$RAW/lqo_ml_perspective/experiment_logs/"*.csv "$OUT/lehmann/"
$PY "$SCRIPTS/lehmann_splits.py" "$RAW/lqo_ml_perspective" "$OUT/lehmann/lehmann_splits.csv"

echo "== 6. Statistics (the numbers in README.md)"
$PY "$SCRIPTS/profile.py" "$OUT" > "$OUT/stats.md"

echo "== 7. Pack"
# README.md / REPRODUCE.md sit next to scripts/ in the delivered zip; copy them if present.
rm -rf "$OUT/scripts"; cp -r "$SCRIPTS" "$OUT/scripts"
DOCS=()
for f in README.md REPRODUCE.md; do
  [ -f "$SCRIPTS/../$f" ] && cp "$SCRIPTS/../$f" "$OUT/$f" && DOCS+=("$f")
done
rm -f "$WORK/lqo_guardrail_datasets_core.zip" "$WORK/spqd_tidy.zip"
(cd "$OUT" && zip -qr "$WORK/lqo_guardrail_datasets_core.zip" "${DOCS[@]}" stats.md scripts hbo_bench eraser lehmann)
(cd "$OUT" && zip -qr "$WORK/spqd_tidy.zip" spqd)
ls -la "$WORK"/*.zip
echo "Done. Raw sources: $RAW   Tables: $OUT"
