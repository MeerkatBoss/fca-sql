#!/usr/bin/env bash
# Fetch the ported systems at the commits the adapters were tested with, and build
# the extra data they read. Run from the repository root after the datasets exist
# (datasets/hbo_bench/hbo_runs.parquet, datasets/lehmann/lehmann_splits.csv).
#
#   bash scripts/setup_ports.sh [RAW_DIR]     (default RAW_DIR=datasets/lqo_data/raw)
#
# Creates under RAW_DIR:
#   BaoForPostgreSQL/   learnedsystems/BaoForPostgreSQL @1c15600   (AGPL-3.0, imported, not copied)
#   hero/               zinchse/hero @9d267c1
#   hero_deps/hbo_bench zinchse/hbo_bench @856f1b2  (HERO's submodule pin; same raw data as 360ee7a)
#   hero_deps/btcnn     handdl/btcnn @43ed42c       (HERO's submodule pin)
#   hbo_root/data/processed/{JOB,sample_queries,tpch_10gb}   HERO's Oracle input (~700 MB)
#   Eraser/             duoyw/Eraser @c89b3f2 (source only)
#   FASTgres/           db-tu-dresden/FASTgres-PVLDBv16 @318d740
#   join-order-benchmark/ gregrahn/join-order-benchmark @a396036 (JOB SQL)
# and datasets/hbo_bench/hbo_queries_sql.csv (JOB + SQ SQL text),
#     datasets/hero/hero_splits.csv (HERO's published train/test splits).
set -euo pipefail

RAW="$(mkdir -p "${1:-datasets/lqo_data/raw}" && cd "${1:-datasets/lqo_data/raw}" && pwd)"
PY="${PYTHON:-.venv/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3)"
PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"   # absolute: used from /tmp below

clone() {  # clone <owner/repo> <dir> <commit>
  if [ ! -d "$RAW/$2/.git" ]; then
    git clone -q "https://github.com/$1" "$RAW/$2"
  fi
  git -C "$RAW/$2" checkout -q "$3"
  echo "  $2 @ $(git -C "$RAW/$2" rev-parse --short HEAD)"
}

echo "== Repositories"
clone learnedsystems/BaoForPostgreSQL BaoForPostgreSQL     1c15600a6d0a5bf09b08405702889eb1783579ca
clone zinchse/hero                    hero                 9d267c15b24f043332c332d9f9a72e4c54a3cf35
clone zinchse/hbo_bench               hero_deps/hbo_bench  856f1b2d383a8423151432fd15ffcf85306760f8
clone handdl/btcnn                    hero_deps/btcnn      43ed42c7433e0bc40632d0a05a875aa4be385a4e
clone duoyw/Eraser                    Eraser               c89b3f241f125936bf3f5f66b3f808555210285c
clone db-tu-dresden/FASTgres-PVLDBv16 FASTgres             318d740c28352ae90bef767812681e955d70d9f3
clone gregrahn/join-order-benchmark   join-order-benchmark a39603662e023e449cb2121997a5034df9e02ebf

echo "== JOB + SQ SQL text"
if [ ! -f datasets/hbo_bench/hbo_queries_sql.csv ]; then
  "$PY" -I datasets/scripts/hbo_sql.py datasets/hbo_bench/hbo_runs.parquet \
      "$RAW/join-order-benchmark" "$RAW/BaoForPostgreSQL/sample_queries" \
      datasets/hbo_bench/hbo_queries_sql.csv
fi

echo "== HERO's published splits"
if [ ! -f datasets/hero/hero_splits.csv ]; then
  "$PY" -I datasets/scripts/hero_splits.py "$RAW/hero" datasets/hbo_bench/hbo_runs.parquet \
      datasets/hero/hero_splits.csv
fi

echo "== HERO: processed hbo_bench data"
if [ ! -d "$RAW/hbo_root/data/processed/JOB" ]; then
  mkdir -p "$RAW/hbo_raw_extracted" "$RAW/hbo_root/data/processed"
  "$PY" -I -c "import py7zr,sys; py7zr.SevenZipFile(sys.argv[1]).extractall(sys.argv[2])" \
      "$RAW/hero_deps/hbo_bench/src/hbo_bench/data/raw/raw_data.7z" "$RAW/hbo_raw_extracted"
  (cd /tmp && "$PY" -I -c "
import sys
sys.path[:0] = [sys.argv[1], sys.argv[1] + '/src']
from process_raw_data import process_raw_data
for bench in ['JOB', 'sample_queries', 'tpch_10gb']:
    process_raw_data(sys.argv[2], sys.argv[3], bench)
    print('  processed', bench)
" "$RAW/hero_deps/hbo_bench" "$RAW/hbo_raw_extracted" "$RAW/hbo_root/data/processed")
fi

echo "Done. Check with: python -m pytest -q tests && python scripts/validate_hero_port.py"
