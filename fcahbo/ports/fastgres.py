"""FASTgres (Woltmann et al., PVLDB 16(11), 2023) as an offline Selector.

Runs FASTgres's own code from a clone of db-tu-dresden/FASTgres-PVLDBv16
(318d740, Apache-2.0; ``FCAHBO_FASTGRES_ROOT``, default
``datasets/lqo_data/raw/FASTgres``):

- query parsing and context (= set of joined tables): ``query.Query``;
- labels: an archive in FASTgres's format built from the workload, with the
  label rule of ``evaluate_queries.label_query`` (hint sets scanned 63 -> 0,
  strictly faster wins, timeouts absent);
- training: ``evaluate_queries.train_context_model`` per context
  (GradientBoostingClassifier, seed 29, 100 estimators, depth 1000 = the CLI
  defaults; single-label contexts become constants);
- prediction: ``evaluate_queries.test_query`` without critical-query detection
  (``-cqd False``, the static setting of the README). Unseen context -> 63 (default).

Hint sets: FASTgres has 6 switches with bit = enabled, most significant first
(hash, merge, nestloop, indexscan, seqscan, indexonlyscan; 63 = default). They
map one-to-one onto the 64 hbo_bench hint sets with bitmap scans enabled.
FASTgres has no dop: candidates are at the workload's default dop.

Database statistics (the part that needs a live database). FASTgres encodes
filter literals with statistics of the *database*, produced by its
``update_db_info.py`` against PostgreSQL with IMDb loaded:

    <db_info>/mm_dict.pkl          per integer column: [min, max]
    <db_info>/label_encoders.pkl   per string column: value -> rank by frequency
    <db_info>/wildcard_dict.json   per LIKE pattern in the queries: cardinality

Column types come from FASTgres's shipped ``db_info/imdb/db_type_dict.json``
(the adapter reads that file instead of asking the database). Pass the
directory as ``db_info`` or set ``FCAHBO_FASTGRES_DB_INFO``.
``placeholder_db_info`` builds stand-ins from the queries' own literals, for
plumbing tests only; results computed with them are not FASTgres results.

The FASTgres modules read ``config.ini`` from the working directory at import;
the adapter imports them from a temporary directory with a complete
``config.ini`` of unused placeholder connections (the shipped one lacks keys
that ``utility.py`` requires).
"""

from __future__ import annotations

import contextlib
import json
import os
import pickle
import sys
import tempfile
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from fcahbo.policies import Candidate, CandidateContext
from fcahbo.workload import Unsupported, check_queries


DEFAULT_FASTGRES_ROOT = "datasets/lqo_data/raw/FASTgres"
FASTGRES_DEFAULT = 63

# FASTgres bit order, most significant first -> hbo_bench bit of that operator.
_FG_TO_HBO_BIT = (4, 5, 6, 1, 0, 2)  # hash, merge, nestloop, indexscan, seqscan, indexonlyscan

_CONFIG = (
    "[DBConnections]\n"
    + "".join(
        f"{key} = dbname=offline_placeholder\n"
        for key in (
            "imdb", "stack_overflow", "stack_overflow_reduced_16",
            "stack_overflow_reduced_13", "stack_overflow_reduced_10", "tpc_h",
        )
    )
)

_MODULES: dict = {}


def fastgres_to_hbo(hint: int) -> int:
    """FASTgres hint int (bit = enabled) -> hbo_bench hint set (bit = disabled)."""
    if not 0 <= hint <= 63:
        raise ValueError("FASTgres hint sets are 0..63")
    bits = bin(hint)[2:].zfill(6)
    return sum(1 << hbo for bit, hbo in zip(bits, _FG_TO_HBO_BIT) if bit == "0")


HBO_TO_FASTGRES = {fastgres_to_hbo(h): h for h in range(64)}


def fastgres_root(path: str | Path | None = None) -> Path:
    root = Path(path or os.environ.get("FCAHBO_FASTGRES_ROOT", DEFAULT_FASTGRES_ROOT))
    if not (root / "evaluate_queries.py").exists():
        raise FileNotFoundError(f"FASTgres clone not found at {root}; set FCAHBO_FASTGRES_ROOT")
    return root.resolve()


@contextlib.contextmanager
def _cwd(path: Path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def _load(root: Path) -> SimpleNamespace:
    if root in _MODULES:
        return _MODULES[root]

    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "config.ini").write_text(_CONFIG)
        with _cwd(Path(tmp)), contextlib.redirect_stdout(open(os.devnull, "w")):
            import evaluate_queries
            import featurize
            import utility
            from query import Query

    d_types = json.loads((root / "db_info" / "imdb" / "db_type_dict.json").read_text())
    # Offline: column types from the shipped file instead of information_schema.
    utility.build_db_type_dict = lambda _db_string: d_types

    modules = SimpleNamespace(
        evaluate=evaluate_queries, featurize=featurize, utility=utility, Query=Query,
        d_types=d_types,
    )
    _MODULES[root] = modules
    return modules


def load_db_info(path: str | Path) -> tuple[dict, dict, dict]:
    path = Path(path)
    missing = [
        name for name in ("mm_dict.pkl", "label_encoders.pkl", "wildcard_dict.json")
        if not (path / name).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"FASTgres database statistics missing in {path}: {missing}. "
            "Produce them with FASTgres's update_db_info.py on PostgreSQL with IMDb "
            "(see docs/lab_server.md)."
        )
    with open(path / "mm_dict.pkl", "rb") as f:
        mm_dict = pickle.load(f)
    with open(path / "label_encoders.pkl", "rb") as f:
        encoders = pickle.load(f)
    wildcard = json.loads((path / "wildcard_dict.json").read_text())
    return mm_dict, encoders, wildcard


class FastgresSelector:
    """Per-context gradient boosting over query filter encodings."""

    SCORE_KIND = "1-class_probability"

    def __init__(
        self,
        workload,
        train_queries: Iterable[str],
        db_info: str | Path | tuple | None = None,
        seed: int = 29,
        estimators: int = 100,
        depth: int = 1000,
        sql: dict[str, str] | None = None,
        root: str | Path | None = None,
    ) -> None:
        queries = check_queries(workload, train_queries, "Training")
        self.workload = workload
        self.dop = getattr(workload, "default_dop", None)
        self.modules = m = _load(fastgres_root(root))

        if sql is None:
            sql = _load_sql(workload)
        missing = sorted(set(workload.queries) - set(sql))
        if missing:
            raise Unsupported(f"FASTgres needs SQL text; missing for {missing[:5]}")

        if db_info is None:
            db_info = os.environ.get("FCAHBO_FASTGRES_DB_INFO")
            if db_info is None:
                raise FileNotFoundError(
                    "FASTgres needs database statistics: pass db_info or set "
                    "FCAHBO_FASTGRES_DB_INFO (see docs/lab_server.md)"
                )
        self.mm_dict, self.encoders, self.wildcard = (
            db_info if isinstance(db_info, tuple) else load_db_info(db_info)
        )

        self._tmp = tempfile.TemporaryDirectory()
        self.query_path = self._tmp.name + "/"
        for query in workload.queries:
            Path(self.query_path, f"{query}.sql").write_text(sql[query])

        with contextlib.redirect_stdout(open(os.devnull, "w")):
            self.query_objects = {
                f"{q}.sql": m.Query(f"{q}.sql", self.query_path) for q in workload.queries
            }

        self.archive = self._archive()
        all_names = sorted(self.query_objects)
        context_queries = m.evaluate.get_context_queries(all_names, self.query_path, self.query_objects)
        self.merged_contexts = {key: {key} for key in context_queries}  # -uc True

        train_names = [f"{q}.sql" for q in queries]
        self.context_models: dict = {}
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            for context in context_queries:
                self.context_models, _ = m.evaluate.train_context_model(
                    context_queries, train_names, context, self.context_models,
                    self.query_objects, None, self.mm_dict, self.encoders, self.wildcard,
                    {}, m.d_types, self.archive, seed, 1.0, 99, self.query_path,
                    estimators, depth,
                )

        self._cache: dict[str, list[tuple[Candidate, CandidateContext]]] = {}

    def _archive(self) -> dict:
        """FASTgres label archive {query.sql: {"<hint>": seconds, "opt": hint}}."""
        archive = {}
        frame = self.workload.frame
        rows = frame.loc[(frame["dop"] == self.dop) & frame["hintset"].isin(HBO_TO_FASTGRES)]
        for query, group in rows.groupby("query"):
            entry, best, best_time = {}, None, None
            by_hint = dict(zip(group["hintset"], zip(group["timed_out"], group["effective_ms"])))
            for fg in range(63, -1, -1):  # label_query order
                timed_out, ms = by_hint[fastgres_to_hbo(fg)]
                if timed_out:
                    continue
                entry[str(fg)] = ms / 1000.0
                if best_time is None or ms / 1000.0 < best_time:
                    best, best_time = fg, ms / 1000.0
            entry["opt"] = best
            archive[f"{query}.sql"] = entry
        return archive

    def prediction(self, query: str) -> int:
        """FASTgres's own predicted hint int for the query."""
        m = self.modules
        with contextlib.redirect_stdout(open(os.devnull, "w")):
            predictions, _ = m.evaluate.test_query(
                f"{query}.sql", self.merged_contexts, None, self.mm_dict, self.encoders,
                self.wildcard, set(), set(), {}, self.query_objects, self.context_models,
                {}, m.d_types, False,
            )
        return int(predictions[f"{query}.sql"])

    def rank_with_context(self, query: str) -> list[tuple[Candidate, CandidateContext]]:
        if query in self._cache:
            return list(self._cache[query])

        m = self.modules
        name = f"{query}.sql"
        query_obj = self.query_objects[name]
        context = m.evaluate.get_from_merged_context(query_obj, self.merged_contexts)
        model = self.context_models.get(context)

        if model is None:
            ranked_hints = []  # unseen context: FASTgres runs the default
        elif isinstance(model, int):
            ranked_hints = [(model, 0.0)]
        else:
            with contextlib.redirect_stdout(open(os.devnull, "w")):
                features = m.featurize.build_feature_dict(
                    query_obj, None, self.mm_dict, self.encoders, self.wildcard, set(), set(), {}
                )
            encoded = m.evaluate.encode_query(context, features, m.d_types)
            proba = model.model.predict_proba(np.reshape(encoded, (1, -1)))[0]
            order = np.argsort(-proba, kind="stable")
            # Binary predict() can choose the second class at a 0.5 tie.
            # Keep FASTgres's own prediction first, then probability order.
            if len(order) > 1 and proba[order[0]] == proba[order[1]]:
                winner = model.predict(encoded)
                first = int(np.flatnonzero(model.model.classes_ == winner)[0])
                order = np.r_[first, order[order != first]]
            ranked_hints = [(int(model.model.classes_[i]), 1.0 - float(proba[i])) for i in order]

        ranked = [
            (
                (fastgres_to_hbo(hint), self.dop),
                CandidateContext(rank=r, score=score, score_kind=self.SCORE_KIND,
                                 extras={"fastgres_hint": hint}),
            )
            for r, (hint, score) in enumerate(ranked_hints)
        ]
        self._cache[query] = ranked
        return list(ranked)

    def rank(self, query: str) -> list[Candidate]:
        return [candidate for candidate, _ in self.rank_with_context(query)]


def placeholder_db_info(sql: dict[str, str], root: str | Path | None = None) -> tuple[dict, dict, dict]:
    """Stand-in statistics from the queries' own literals. PLUMBING TESTS ONLY.

    Integer ranges, string vocabularies and LIKE cardinalities of the real
    database are unknown here, so encodings (and therefore predictions) differ
    from FASTgres's. Never report results computed with these.
    """
    m = _load(fastgres_root(root))
    mm = defaultdict(dict)
    values = defaultdict(lambda: defaultdict(set))
    wildcard = defaultdict(dict)

    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(open(os.devnull, "w")):
        for query, text in sql.items():
            Path(tmp, f"{query}.sql").write_text(text)
            q = m.Query(f"{query}.sql", tmp + "/")
            for table, columns in q.attributes.items():
                for column, ops in columns.items():
                    kind = m.d_types[table][column]
                    for op, value in ops.items():
                        if isinstance(value, dict):
                            continue
                        if kind == "integer" and not isinstance(value, str):
                            for v in (value if isinstance(value, list) else [value]):
                                lo, hi = mm[table].get(column, (v, v))
                                mm[table][column] = [min(lo, v), max(hi, v)]
                        elif op in ("like", "not_like", "ilike"):
                            wildcard[table]["max"] = 1
                        else:
                            for v in (value if isinstance(value, list) else [value]):
                                values[table][column].add(str(v))

    encoders = defaultdict(dict)
    for table, columns in values.items():
        for column, vocabulary in columns.items():
            encoder = m.utility.MyLabelEncoder()
            vocabulary = sorted(vocabulary)
            encoder.fit(vocabulary, list(range(len(vocabulary))))
            encoders[table][column] = encoder

    return dict(mm), dict(encoders), dict(wildcard)


def _load_sql(workload) -> dict[str, str]:
    path = Path(getattr(workload, "root", "datasets/hbo_bench")) / "hbo_queries_sql.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run datasets/scripts/hbo_sql.py")
    frame = pd.read_csv(path)
    return dict(zip(frame["query"], frame["sql"]))
