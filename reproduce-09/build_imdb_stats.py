"""Derive the subset of FASTgres statistics read by JOB + SQ from JOB Parquet tables.

Source: https://huggingface.co/datasets/liangyc/job/tree/51a5d2387a6a63ebbf80fde95d2db597edf345e5/data
Pass a directory containing the .parquet files (one per table). Requires duckdb.
"""

import contextlib
import collections
import json
import os
import sys
import tempfile
from pathlib import Path
import pandas as pd
import duckdb
from fcahbo.ports.fastgres import _load, fastgres_root
from port_eval import DATA, OUT


def build(source):
    m = _load(fastgres_root())
    needed = collections.defaultdict(set)
    with (
        tempfile.TemporaryDirectory() as tmp,
        open(os.devnull, "w") as log,
        contextlib.redirect_stdout(log),
    ):
        for b, q, sql in pd.read_csv(DATA / "hbo_queries_sql.csv").itertuples(index=False):
            Path(tmp, f"{q}.sql").write_text(sql)
            obj = m.Query(f"{q}.sql", tmp + "/")
            for t, cols in obj.attributes.items():
                for c, ops in cols.items():
                    for op, v in ops.items():
                        if isinstance(v, dict):
                            continue
                        label = (
                            "minmax"
                            if m.d_types[t][c] == "integer"
                            else "wildcards"
                            if op in ("like", "not_like")
                            else "ranks"
                        )
                        needed[label, t, c].update(v if isinstance(v, list) else [v])
    db = duckdb.connect(config={"threads": 2, "memory_limit": "1200MB"})
    out = {"minmax": {}, "wildcards": {}, "ranks": {}}
    for (label, t, c), values in sorted(needed.items()):
        assert t.isidentifier() and c.isidentifier()
        db.read_parquet(str(source / f"{t}.parquet")).create_view("imdb", replace=True)
        dst = out[label].setdefault(t, {})
        if label == "minmax":
            dst[c] = db.execute(f'SELECT min("{c}"),max("{c}") FROM imdb').fetchall()[0]
        elif label == "wildcards":
            dst["max"] = db.execute("SELECT count(*) FROM imdb").fetchall()[0][0]
            dst[c] = {}
            for pat in sorted(values):
                n = db.execute(f'SELECT count(*) FROM imdb WHERE "{c}" LIKE ?', [pat]).fetchall()[
                    0
                ][0]
                if n:
                    dst[c][pat] = n
        else:
            # FASTgres sorts frequency ascending. Break equal-count ties deterministically.
            db.execute(f'''CREATE OR REPLACE TEMP TABLE freq AS
                           SELECT "{c}" AS term,count("{c}") AS n FROM imdb GROUP BY 1''').fetchall()
            n = db.execute("SELECT count(*) FROM freq").fetchall()[0][0]
            ranks = db.execute(
                """SELECT term, position FROM
                  (SELECT term,row_number() OVER (ORDER BY n,term NULLS FIRST)-1 AS position FROM freq)
                  WHERE term IN (SELECT unnest(?))""",
                [sorted(values)],
            ).fetchall()
            dst[c] = {"n": n, "rank": dict(ranks)}
        print(label, t, c, flush=True)
    (OUT / "imdb_stats.json").write_text(json.dumps(out, indent=2, sort_keys=True))


if __name__ == "__main__":
    build(Path(sys.argv[1]))
