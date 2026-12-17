"""Write every JOB and SQ query of hbo_bench as <name>.sql, for FASTgres's update_db_info.py.

Usage: python scripts/lab/export_sql.py OUT_DIR [datasets/hbo_bench/hbo_queries_sql.csv]
"""

import sys
from pathlib import Path

import pandas as pd


def main(out: str, csv: str = "datasets/hbo_bench/hbo_queries_sql.csv") -> None:
    frame = pd.read_csv(csv)
    target = Path(out)
    target.mkdir(parents=True, exist_ok=True)
    for name, sql in zip(frame["query"], frame["sql"]):
        (target / f"{name}.sql").write_text(sql)
    print(f"Wrote {len(frame)} queries to {target}/ ({frame['benchmark'].value_counts().to_dict()})")


if __name__ == "__main__":
    main(*sys.argv[1:])
