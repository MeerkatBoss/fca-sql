import importlib.util
import unittest

from _hbo_synthetic import synthetic_raw

from fcahbo.io.hbo import HboWorkload
from fcahbo.ports.fastgres import HBO_TO_FASTGRES, fastgres_to_hbo


def _fastgres_available():
    try:
        from fcahbo.ports.fastgres import fastgres_root

        fastgres_root()
    except FileNotFoundError:
        return False
    return all(
        importlib.util.find_spec(m) is not None
        for m in ("mo_sql_parsing", "alive_progress", "psycopg2", "tqdm")
    )


class HintMappingTest(unittest.TestCase):
    def test_default_and_single_switches(self):
        self.assertEqual(fastgres_to_hbo(63), 0)            # all enabled = default
        self.assertEqual(fastgres_to_hbo(63 - 32), 1 << 4)  # hash join off
        self.assertEqual(fastgres_to_hbo(63 - 16), 1 << 5)  # merge join off
        self.assertEqual(fastgres_to_hbo(63 - 8), 1 << 6)   # nested loop off
        self.assertEqual(fastgres_to_hbo(63 - 4), 1 << 1)   # index scan off
        self.assertEqual(fastgres_to_hbo(63 - 2), 1 << 0)   # seq scan off
        self.assertEqual(fastgres_to_hbo(63 - 1), 1 << 2)   # index-only scan off

    def test_bijection_onto_bitmap_enabled_hint_sets(self):
        self.assertEqual(len(HBO_TO_FASTGRES), 64)
        self.assertTrue(all(not (h >> 3) & 1 for h in HBO_TO_FASTGRES))
        self.assertTrue(all(fastgres_to_hbo(f) == h for h, f in HBO_TO_FASTGRES.items()))


SQL = {
    "qa": "SELECT MIN(t.title) FROM title AS t, kind_type AS kt "
          "WHERE t.kind_id = kt.id AND kt.kind = 'movie' AND t.production_year > 2000;",
    "qb": "SELECT MIN(t.title) FROM title AS t, kind_type AS kt "
          "WHERE t.kind_id = kt.id AND kt.kind = 'episode' AND t.production_year > 1990;",
    "qc": "SELECT MIN(t.title) FROM title AS t, kind_type AS kt "
          "WHERE t.kind_id = kt.id AND kt.kind = 'movie' AND t.production_year > 1950;",
    # Another table set (context) than the training queries. FASTgres's Query
    # cannot parse single-table FROM clauses; JOB/SQ have none.
    "qd": "SELECT MIN(t.title) FROM title AS t, movie_companies AS mc "
          "WHERE t.id = mc.movie_id AND t.production_year > 2010;",
}


@unittest.skipUnless(_fastgres_available(), "FASTgres clone or its dependencies missing")
class FastgresSelectorTest(unittest.TestCase):
    def setUp(self):
        from fcahbo.ports.fastgres import FastgresSelector, placeholder_db_info

        # qa and qb are fastest with nested loops off (FASTgres 55), qc with hash off.
        overrides = {
            ("qa", 64, 64): {"exec_ms": 10.0},
            ("qb", 64, 64): {"exec_ms": 10.0},
            ("qc", 64, 16): {"exec_ms": 10.0},
        }
        raw = synthetic_raw(queries=tuple(SQL), dops=(64,), overrides=overrides)
        self.workload = HboWorkload(frame=raw, dops=64)
        self.selector = FastgresSelector(
            self.workload, ["qa", "qb", "qc"], db_info=placeholder_db_info(SQL), sql=SQL
        )

    def test_labels_follow_fastgres_rule(self):
        self.assertEqual(self.selector.archive["qa.sql"]["opt"], HBO_TO_FASTGRES[64])
        self.assertEqual(self.selector.archive["qc.sql"]["opt"], HBO_TO_FASTGRES[16])

    def test_top1_is_fastgres_prediction(self):
        for query in ("qa", "qb", "qc"):
            ranked = self.selector.rank(query)
            self.assertEqual(ranked[0], (fastgres_to_hbo(self.selector.prediction(query)), 64))

    def test_tied_probabilities_follow_native_prediction(self):
        from unittest.mock import patch
        import numpy as np

        observer = next(v for v in self.selector.context_models.values() if not isinstance(v, int))
        clf = observer.model
        winner = int(clf.classes_[1])
        with patch.object(clf, "predict_proba", return_value=np.array([[0.5, 0.5]])), \
             patch.object(clf, "predict", return_value=np.array([winner])):
            self.assertEqual(self.selector.prediction("qa"), winner)
            self.assertEqual(self.selector.rank("qa")[0], (fastgres_to_hbo(winner), 64))

    def test_unseen_context_runs_default(self):
        self.assertEqual(self.selector.rank("qd"), [])
        self.assertEqual(self.selector.prediction("qd"), 63)


if __name__ == "__main__":
    unittest.main()
