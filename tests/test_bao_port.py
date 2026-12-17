import importlib.util
import math
import tempfile
import unittest
from pathlib import Path

from _hbo_synthetic import synthetic_raw

from fcahbo.io.hbo import HboWorkload
from fcahbo.ports.bao import _relations, normalize_plan, parse_arms


HEADER = """
static void set_arm_options(int arm) {
  enable_hashjoin = false;
  switch (arm) {
  case 0:
    enable_hashjoin = true; enable_indexscan = true; enable_mergejoin = true;
    enable_nestloop = true; enable_seqscan = true; enable_indexonlyscan = true;
    break;
  case 1:
    enable_hashjoin = true; enable_indexonlyscan = true; enable_indexscan = true;
    enable_mergejoin = true; enable_seqscan = true;
    break;
  default:
    elog(ERROR, "Invalid arm index %d selected.", arm);
  }
}
"""


def _bao_available():
    try:
        from fcahbo.ports.bao import bao_root

        bao_root()
    except FileNotFoundError:
        return False
    return importlib.util.find_spec("torch") is not None


class ArmParsingTest(unittest.TestCase):
    def test_arms_map_to_hbo_hint_sets(self):
        with tempfile.TemporaryDirectory() as tmp:
            header = Path(tmp) / "bao_planner.h"
            header.write_text(HEADER)
            # arm 0 = default; arm 1 disables nested loop = hbo bit 6
            self.assertEqual(parse_arms(header), [0, 64])

    @unittest.skipUnless(_bao_available(), "BaoForPostgreSQL clone or torch missing")
    def test_real_header_has_26_distinct_arms_without_bitmap(self):
        from fcahbo.ports.bao import bao_root

        arms = parse_arms(bao_root() / "pg_extension" / "bao_planner.h")
        self.assertEqual(len(arms), 26)
        self.assertEqual(len(set(arms)), 26)
        self.assertEqual(arms[:3], [0, 64, 34])
        self.assertTrue(all(not (h >> 3) & 1 for h in arms))  # bitmap never off


class NormalizePlanTest(unittest.TestCase):
    def test_drops_init_plans_and_collapses_bitmap_sets(self):
        plan = {
            "Node Type": "Sort",
            "Plans": [
                {"Node Type": "Seq Scan", "Relation Name": "x",
                 "Parent Relationship": "exec_init_plan"},
                {"Node Type": "Bitmap Heap Scan", "Relation Name": "t",
                 "Parent Relationship": "Outer",
                 "Plans": [{
                     "Node Type": "BitmapOr",
                     "Plans": [
                         {"Node Type": "Bitmap Index Scan", "Index Name": "t_a"},
                         {"Node Type": "Bitmap Index Scan", "Index Name": "t_b"},
                     ],
                 }]},
            ],
        }
        out = normalize_plan(plan)

        self.assertEqual(len(out["Plans"]), 1)
        bitmap_or = out["Plans"][0]["Plans"][0]
        self.assertEqual([c["Index Name"] for c in bitmap_or["Plans"]], ["t_a"])
        self.assertEqual(len(plan["Plans"]), 2)  # input untouched


class RelationsTest(unittest.TestCase):
    def test_relations_longest_first(self):
        plans = [{"Plan": {"Node Type": "Hash Join", "Plans": [
            {"Node Type": "Seq Scan", "Relation Name": "title"},
            {"Node Type": "Seq Scan", "Relation Name": "movie_info_idx"},
        ]}}]
        self.assertEqual(_relations(plans), ["movie_info_idx", "title"])


def _plan(hintset):
    nested = not (hintset >> 6) & 1
    return {
        "Node Type": "Aggregate", "Total Cost": 10.0 + hintset, "Plan Rows": 1,
        "Plans": [{
            "Node Type": "Nested Loop" if nested else "Hash Join",
            "Total Cost": 5.0 + hintset, "Plan Rows": 100 + hintset,
            "Plans": [
                {"Node Type": "Seq Scan", "Relation Name": "a",
                 "Total Cost": 1.0, "Plan Rows": 10},
                {"Node Type": "Index Scan", "Relation Name": "b",
                 "Total Cost": 2.0 + hintset, "Plan Rows": 5},
            ],
        }],
    }


def _bitmap_plan(index_name):
    return {
        "Node Type": "Aggregate", "Total Cost": 10.0, "Plan Rows": 1,
        "Plans": [{
            "Node Type": "Hash Join", "Total Cost": 5.0, "Plan Rows": 100,
            "Plans": [
                {"Node Type": "Seq Scan", "Relation Name": "a", "Total Cost": 1.0, "Plan Rows": 10},
                {"Node Type": "Bitmap Heap Scan", "Relation Name": "b", "Total Cost": 2.0, "Plan Rows": 5,
                 "Plans": [{"Node Type": "Bitmap Index Scan", "Index Name": index_name,
                            "Total Cost": 1.0, "Plan Rows": 5}]},
            ],
        }],
    }


class FakePlanWorkload(HboWorkload):
    def plan(self, query, candidate):
        if query == "qc" and candidate[0] == 64:
            return {"Node Type": "Result", "Total Cost": 0.0, "Plan Rows": 1}
        if query == "qd" and candidate[0] == 32:
            return _bitmap_plan("idx_unknown")  # no training relation in the name
        if query == "qd" and candidate[0] == 34:
            return _bitmap_plan("a_pkey")       # "a" is a training relation
        return _plan(candidate[0])


@unittest.skipUnless(_bao_available(), "BaoForPostgreSQL clone or torch missing")
class BaoSelectorTest(unittest.TestCase):
    def make(self, seed=0):
        from fcahbo.ports.bao import BaoSelector

        workload = FakePlanWorkload(frame=synthetic_raw(queries=("qa", "qb", "qc", "qd"), dops=(64,)), dops=64)
        return BaoSelector(workload, ["qa", "qb"], arms="bao5", seed=seed)

    def test_ranks_only_arm_candidates_with_scores(self):
        selector = self.make()
        ranked = selector.rank_with_context("qa")

        self.assertEqual(len(ranked), 5)
        self.assertEqual({c for c, _ in ranked}, {(h, 64) for h in selector.hintsets})
        scores = [ctx.score for _, ctx in ranked]
        self.assertEqual(scores, sorted(scores))
        self.assertEqual(ranked[0][1].score_kind, "predicted_ms")

    def test_same_seed_same_model(self):
        # On a GPU, some sums run in varying order, so scores may differ in the
        # last digits (about 1e-5 relative); rankings must still match.
        a = self.make(seed=3).rank_with_context("qa")
        b = self.make(seed=3).rank_with_context("qa")
        self.assertEqual([c for c, _ in a], [c for c, _ in b])
        for (_, x), (_, y) in zip(a, b):
            self.assertAlmostEqual(x.score, y.score, delta=1e-3 * abs(x.score))

    def test_bitmap_index_without_known_relation_is_ranked_last(self):
        selector = self.make()
        scores = {c: ctx.score for c, ctx in selector.rank_with_context("qd")}
        self.assertTrue(math.isinf(scores[(32, 64)]))
        self.assertFalse(math.isinf(scores[(34, 64)]))
        self.assertEqual(selector.rank("qd")[-1], (32, 64))

    def test_unfeaturizable_plan_is_ranked_last(self):
        ranked = self.make().rank_with_context("qc")
        self.assertEqual(ranked[-1][0], (64, 64))
        self.assertTrue(math.isinf(ranked[-1][1].score))


if __name__ == "__main__":
    unittest.main()