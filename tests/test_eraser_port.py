import importlib.util
import unittest

from _hbo_synthetic import synthetic_raw

from fcahbo.io.hbo import HboWorkload
from fcahbo.policies import CandidateContext, Decision, GuardedPolicy
from fcahbo.ports.eraser import (
    _stage1_flags,
    alias_columns,
    qualify_filter,
    qualify_plan,
    commute_constants,
    strip_annotations,
)


SQL = (
    "SELECT MIN(t.title) FROM title AS t, movie_info AS mi "
    "WHERE t.id = mi.movie_id AND mi.info = 'x.y' AND t.production_year > 2000;"
)


def _eraser_available():
    try:
        from fcahbo.ports.eraser import eraser_root

        eraser_root()
    except FileNotFoundError:
        return False
    return all(
        importlib.util.find_spec(m) is not None
        for m in ("torch", "sql_metadata", "plotly", "psycopg2")
    )


class QualifyTest(unittest.TestCase):
    def test_alias_columns_ignore_literals(self):
        self.assertEqual(
            alias_columns(SQL),
            {"t": {"title", "id", "production_year"}, "mi": {"movie_id", "info"}},
        )

    def test_qualifies_bare_columns_only_outside_literals(self):
        self.assertEqual(
            qualify_filter("((info)::text = 'info'::text)", "mi", {"info", "movie_id"}),
            "((mi.info)::text = 'info'::text)",
        )
        self.assertEqual(
            qualify_filter("((production_year > 2000) AND (t.id > 1))", "t", {"production_year", "id"}),
            "((t.production_year > 2000) AND (t.id > 1))",
        )

    def test_does_not_touch_functions_or_other_aliases(self):
        self.assertEqual(
            qualify_filter("(lower(title) = mi.info)", "t", {"title", "info"}),
            "(lower(t.title) = mi.info)",
        )

    def test_strips_opengauss_llvm_annotation(self):
        self.assertEqual(
            strip_annotations("((production_year <= 2000)), (LLVM Optimized)"),
            "((production_year <= 2000))",
        )
        self.assertEqual(strip_annotations("(a = 'x, (y)')"), "(a = 'x, (y)')")
        plan = {"Node Type": "Seq Scan", "Alias": "t",
                "Filter": "(production_year <= 2000), (LLVM Optimized)"}
        self.assertEqual(
            qualify_plan(plan, {"t": {"production_year"}})["Filter"],
            "(t.production_year <= 2000)",
        )

    def test_constant_first_comparisons_are_commuted(self):
        self.assertEqual(
            commute_constants("((t.production_year <= 2015) AND (1990 < t.production_year))"),
            "((t.production_year <= 2015) AND (t.production_year > 1990))",
        )
        self.assertEqual(commute_constants("(2.5 >= mi.x)"), "(mi.x <= 2.5)")
        self.assertEqual(commute_constants("(t.a = '(1 < t.b)')"), "(t.a = '(1 < t.b)')")

    def test_qualify_plan_copies(self):
        plan = {"Node Type": "Hash Join", "Plans": [
            {"Node Type": "Seq Scan", "Alias": "mi", "Filter": "((info)::text = 'a'::text)"},
        ]}
        out = qualify_plan(plan, alias_columns(SQL))
        self.assertEqual(out["Plans"][0]["Filter"], "((mi.info)::text = 'a'::text)")
        self.assertEqual(plan["Plans"][0]["Filter"], "((info)::text = 'a'::text)")


class Stage1FlagsTest(unittest.TestCase):
    def test_presets_and_measured(self):
        self.assertEqual(_stage1_flags("none"), (False,) * 4)
        self.assertEqual(_stage1_flags("all"), (True,) * 4)
        self.assertEqual(
            _stage1_flags({"structure": 0.7, "join": 0.5, "table": 0.0, "filter": 0.6}),
            (False, True, True, False),  # table 0 -> 0.5 as in ShiftedManager
        )
        with self.assertRaises(ValueError):
            _stage1_flags({"structure": 1.0})


ARMS = (0, 64, 32, 16)


def _plan(hintset):
    join = "Hash Join" if (hintset >> 6) & 1 else "Nested Loop"
    return {
        "Node Type": "Aggregate", "Total Cost": 10.0, "Plan Rows": 1,
        "Plans": [{
            "Node Type": join, "Total Cost": 5.0, "Plan Rows": 100,
            "Hash Cond": "(t.id = mi.movie_id)",
            "Plans": [
                {"Node Type": "Seq Scan", "Relation Name": "title", "Alias": "t",
                 "Filter": "(production_year > 2000)", "Total Cost": 1.0, "Plan Rows": 10},
                {"Node Type": "Seq Scan" if hintset & 32 else "Index Scan",
                 "Relation Name": "movie_info", "Alias": "mi",
                 "Filter": "((info)::text = 'x'::text)", "Total Cost": 2.0, "Plan Rows": 5},
            ],
        }],
    }


class PlanWorkload(HboWorkload):
    def plan(self, query, candidate):
        return _plan(candidate[0])


class TrueLatencySelector:
    """Scores = sign x true runtime: sign 1 is a perfect model, -1 always wrong."""

    def __init__(self, workload, sign):
        self.workload, self.sign = workload, sign

    def rank_with_context(self, query):
        rows = sorted(
            ((h, 64), self.sign * self.workload.row(query, (h, 64))["effective_ms"])
            for h in ARMS
        )
        rows.sort(key=lambda r: r[1])
        return [(c, CandidateContext(rank=i, score=s)) for i, (c, s) in enumerate(rows)]

    def rank(self, query):
        return [c for c, _ in self.rank_with_context(query)]


@unittest.skipUnless(_eraser_available(), "Eraser clone or its dependencies missing")
class EraserGuardTest(unittest.TestCase):
    def setUp(self):
        queries = tuple(f"q{i}" for i in range(12))
        overrides = {(q, 64, 64): {"exec_ms": 50.0 + i} for i, q in enumerate(queries)}
        raw = synthetic_raw(queries=queries, dops=(64,), overrides=overrides)
        self.workload = PlanWorkload(frame=raw, dops=64)
        self.sql = {q: SQL for q in queries}
        self.train, self.test = queries[:9], queries[9:]

    def guard(self, sign, stage1="none"):
        from fcahbo.ports.eraser import EraserGuard

        selector = TrueLatencySelector(self.workload, sign)
        return selector, EraserGuard(
            self.workload, self.train, selector, stage1=stage1, sql=self.sql
        )

    def test_trusts_a_perfect_model(self):
        selector, guard = self.guard(sign=1)
        for query in self.test:
            self.assertEqual(guard.choice(query), selector.rank(query)[0])
            self.assertIs(guard.decide(query, selector.rank(query)[0]), Decision.ALLOW)

    def test_overrides_an_inverted_model(self):
        selector, guard = self.guard(sign=-1)
        policy = GuardedPolicy(selector, guard, on_veto="next")
        for query in self.test:
            self.assertNotEqual(policy(query), selector.rank(query)[0])

    def test_unscorable_default_falls_back_to_default(self):
        from fcahbo.ports.eraser import EraserGuard

        class InfDefault(TrueLatencySelector):
            def rank_with_context(self, query):
                ranked = super().rank_with_context(query)
                if query == self.inf_query:
                    ranked = [
                        (c, CandidateContext(rank=ctx.rank, score=float("inf") if c == (0, 64) else ctx.score))
                        for c, ctx in ranked
                    ]
                return ranked

        selector = InfDefault(self.workload, 1)
        selector.inf_query = self.test[0]
        guard = EraserGuard(self.workload, self.train, selector, sql=self.sql)
        self.assertEqual(guard.choice(self.test[0]), (0, 64))

    def test_requires_a_scored_default(self):
        from fcahbo.ports.eraser import EraserGuard

        class NoDefault(TrueLatencySelector):
            def rank_with_context(self, query):
                ranked = [x for x in super().rank_with_context(query) if x[0] != (0, 64)]
                return [(c, CandidateContext(rank=i, score=ctx.score)) for i, (c, ctx) in enumerate(ranked)]

        with self.assertRaises(ValueError):
            EraserGuard(self.workload, self.train, NoDefault(self.workload, 1), sql=self.sql)


if __name__ == "__main__":
    unittest.main()
