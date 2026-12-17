import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from fcahbo.fca import (
    CUSTOM8_ARMS,
    PRIMARY_ARMS,
    FcaGuard,
    cost_candidates,
    cost_decide,
    cost_fit_list,
    cost_weights,
    enumerate_extents,
    lazy_fca,
    concept_pool,
    members,
    minimal_rules,
    pack_rows,
    reduce_columns,
    selected,
)
from fcahbo.policies import Decision

A = "sql:attr_a"   # shared by the regressing training queries
B = "sql:attr_b"   # shared by the safe training queries

TRAIN_QUERY = {
    "1a": (A, True),
    "2a": (A, True),
    "3a": (A, True),
    "4a": (B, False),
    "5a": (B, False),
    "6a": (B, False),
}

TEST_QUERIES = {
    "7a": {B},           # matches the negative intent only
    "8a": {A},           # matches the positive intent only
    "9a": {A, B},        # conflict
    "5c": set(),         # silence
}

DEFAULT_PLAN = {
    "Node Type": "Nested Loop",
    "Total Cost": 100.0,
    "Plan Rows": 1000.0,
    "Plans": [
        {
            "Node Type": "Seq Scan",
            "Relation Name": "t1",
            "Plan Rows": 100.0,
        },
        {
            "Node Type": "Seq Scan",
            "Relation Name": "t2",
            "Plan Rows": 100.0,
        },
    ],
}


class FakeRuns:
    benchmark = "TEST"
    dop = 64

    def __init__(self, frame, benchmark="TEST", dop=64):
        self.frame = frame
        self.benchmark = benchmark
        self.dop = dop
        self._lookup = frame.set_index(
            ["query", "hintset"], drop=False
        )

    @property
    def queries(self):
        return tuple(sorted(self.frame["query"].unique()))

    def get(self, query, hintset):
        return self._lookup.loc[(query, hintset)]


def make_frame(queries, regressed):
    rows = []
    for query in queries:
        rows.append({
            "query": query,
            "hintset": 0,
            "plan_id": "pdef",
            "same_plan_as_default": True,
            "label": "safe",
            "rel_latency": 1.0,
            "exec_ms": 100.0,
            "effective_ms": 100.0,
            "default_ms": 100.0,
            "timed_out": False,
        })
        is_regression = query in regressed
        rows.append({
            "query": query,
            "hintset": 64,
            "plan_id": "p64",
            "same_plan_as_default": False,
            "label": "regression" if is_regression else "improvement",
            "rel_latency": 2.0 if is_regression else 0.5,
            "exec_ms": 200.0 if is_regression else 50.0,
            "effective_ms": 200.0 if is_regression else 50.0,
            "default_ms": 100.0,
            "timed_out": False,
        })
        # A second guarded-style arm with a changed plan and a
        # regression label: must pass through unguarded.
        rows.append({
            "query": query,
            "hintset": 34,
            "plan_id": "p34",
            "same_plan_as_default": False,
            "label": "regression",
            "rel_latency": 3.0,
            "exec_ms": 300.0,
            "effective_ms": 300.0,
            "default_ms": 100.0,
            "timed_out": False,
        })
    return pd.DataFrame(rows)


def sql_attributes(queries):
    attrs = dict.fromkeys(queries, frozenset())
    for query, (attr, regressed) in TRAIN_QUERY.items():
        if query in attrs:
            attrs[query] = frozenset({attr})
    for query, extra in TEST_QUERIES.items():
        if query in attrs:
            attrs[query] = frozenset(extra)
    return {(FakeRuns.benchmark, query): value
            for query, value in attrs.items()}


def plan_catalog(queries):
    return {(query, "pdef"): DEFAULT_PLAN for query in queries}


class MiningTest(unittest.TestCase):
    def test_bits_and_members_roundtrip(self):
        vector = np.array([True, False, True])
        self.assertEqual(list(members(5)), [0, 2])
        self.assertEqual(pack_rows(np.array([[True, False, True]])), [5])

    def test_reduce_columns_filters_support_constant_and_duplicates(self):
        matrix = np.array([
            [True, True, True, True],    # q0
            [False, True, False, False], # q0
            [True, True, False, True],   # q1
            [True, True, False, True],   # q2
        ])
        qid = np.array([0, 0, 1, 2])
        # col 0: three distinct queries, kept; col 1: constant, dropped;
        # col 2: one query, dropped; col 3: duplicate of col 0, dropped.
        self.assertEqual(reduce_columns(matrix, qid), [0])

    def test_reduce_columns_empty_vocabulary(self):
        self.assertEqual(
            reduce_columns(np.zeros((4, 0), bool), np.zeros(4, int)),
            [],
        )

    def test_concept_pool_matches_independent_enumeration(self):
        # Three regressing queries share A, three safe ones share B.
        x = np.array([
            [True, False],
            [True, False],
            [True, False],
            [False, True],
            [False, True],
            [False, True],
        ])
        y = np.array([True, True, True, False, False, False])

        n, pool = concept_pool(x, y, 3, 1)
        self.assertEqual(n, len(enumerate_extents(x)))
        neg, pos = selected(pool, 3, 1)
        # Intents index the columns: bit 0 is A, bit 1 is B.
        self.assertEqual(pos, [0b01])
        self.assertEqual(neg, [0b10])

    def test_no_concept_can_exceed_block_size(self):
        x = np.ones((2, 1), dtype=bool)
        y = np.ones(2, dtype=bool)
        for support, delta in [(3, 1), (1, 3)]:
            with self.subTest(support=support, delta=delta):
                self.assertEqual(concept_pool(x, y, support, delta), (0, []))

    def test_minimal_rules_drops_supersets(self):
        # The intent covering both columns is subsumed by column A alone.
        neg, pos = minimal_rules([set(), {0b11, 0b01}])
        self.assertEqual(neg, [])
        self.assertEqual(pos, [0b01])

    def test_lazy_fca_averages_positive_shares(self):
        x = np.array([
            [True, False],
            [True, False],
            [True, False],
            [False, True],
            [False, True],
            [False, True],
        ])
        y = np.array([True, True, True, False, False, False])
        # A safe query with no attributes: every intersection is the
        # full extent (share 0.5). An A-like query: A extent (1.0) and
        # the full extent (0.5).
        scores = lazy_fca(x, np.array([[False, False], [True, False]]), y)
        self.assertAlmostEqual(scores[0], 0.5)
        self.assertAlmostEqual(scores[1], 0.75)


class CostMachineryTest(unittest.TestCase):
    def test_weights(self):
        regressed = np.array([True, False])
        cost_ms = np.array([150.0, 50.0])
        default_ms = np.array([100.0, 100.0])

        np.testing.assert_allclose(
            cost_weights(regressed, cost_ms, default_ms, "unit"),
            [1.0, -1.0],
        )
        np.testing.assert_allclose(
            cost_weights(regressed, cost_ms, default_ms, "ms"),
            [50.0, -50.0],
        )
        np.testing.assert_allclose(
            cost_weights(regressed, cost_ms, default_ms, "protect2"),
            [50.0, -100.0],
        )
        with self.assertRaises(ValueError):
            cost_weights(regressed, cost_ms, default_ms, "nope")

    def test_candidates_require_two_families(self):
        # The A extent covers one family only: no candidate remains.
        x = np.array([
            [True, False],
            [True, False],
            [True, False],
            [False, True],
        ])
        groups = np.array([0, 0, 0, 1])
        covered, keep = cost_candidates(x, groups)
        self.assertEqual(covered.shape[0], 0)

    def test_fit_list_blocks_with_one_allow_exception(self):
        # Four regressions share A (families 0/1), three safe queries
        # share B (families 1/0). Unit weights sum to +1, so the block
        # default is "block" and the safe extent becomes an exception.
        x = np.array([
            [True, False],
            [True, False],
            [True, False],
            [True, False],
            [False, True],
            [False, True],
            [False, True],
        ])
        groups = np.array([0, 1, 0, 1, 1, 0, 1])
        weights = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0])
        covered = np.array([
            [True, True, True, True, False, False, False],
            [False, False, False, False, True, True, True],
        ])

        model = cost_fit_list(x, groups, covered, [0, 1], weights)
        self.assertTrue(model["block_default"])
        self.assertEqual(len(model["rules"]), 1)

        blocked, rule = cost_decide(model, x)
        self.assertTrue(blocked[:4].all())       # regressions blocked
        self.assertFalse(blocked[4:].any())      # exceptions allowed
        self.assertEqual(rule[0], -1)            # no exception matched
        self.assertEqual(rule[4], 0)             # exception fired

    def test_fit_list_without_candidates_is_the_constant(self):
        x = np.zeros((4, 2), bool)
        covered = np.zeros((0, 4), bool)
        model = cost_fit_list(
            x, np.zeros(4, int), covered, [],
            np.array([1.0, -1.0, 1.0, -1.0]),
        )
        self.assertFalse(model["block_default"])
        self.assertEqual(model["rules"], [])


class FcaGuardTest(unittest.TestCase):
    ALL_QUERIES = list(TRAIN_QUERY) + list(TEST_QUERIES)

    def make_guard(self, **kwargs):
        regressed = {
            query for query, (_, reg) in TRAIN_QUERY.items() if reg
        }
        frame = make_frame(self.ALL_QUERIES, regressed)
        runs = FakeRuns(frame)
        kwargs.setdefault("arms", (64,))
        method = kwargs.pop("method", "strict")
        with patch(
            "fcahbo.fca.load_plan_catalog",
            return_value=plan_catalog(self.ALL_QUERIES),
        ), patch(
            "fcahbo.fca.load_sql_attributes",
            return_value=sql_attributes(self.ALL_QUERIES),
        ):
            return FcaGuard(
                runs, list(TRAIN_QUERY), method=method, **kwargs
            )

    def test_positive_intent_vetoes(self):
        guard = self.make_guard()
        self.assertIs(guard.decide("1a", (64, 64)), Decision.VETO)
        self.assertIs(guard.decide("8a", (64, 64)), Decision.VETO)

    def test_negative_intent_allows(self):
        guard = self.make_guard()
        self.assertIs(guard.decide("4a", (64, 64)), Decision.ALLOW)
        self.assertIs(guard.decide("7a", (64, 64)), Decision.ALLOW)

    def test_strict_abstains_on_silence_and_conflict(self):
        guard = self.make_guard(method="strict")
        self.assertIs(guard.decide("5c", (64, 64)), Decision.ABSTAIN)
        self.assertIs(guard.decide("9a", (64, 64)), Decision.ABSTAIN)

    def test_rate_fallback_blocks_when_mostly_regressing(self):
        # 3 regressions and 3 safes: rate 0.5 blocks the fallback.
        guard = self.make_guard(method="strict_rate")
        self.assertIs(guard.decide("5c", (64, 64)), Decision.VETO)

    def test_lazy_fallback_never_abstains(self):
        guard = self.make_guard(method="strict_lazy")
        for query in TEST_QUERIES:
            self.assertIn(
                guard.decide(query, (64, 64)),
                (Decision.ALLOW, Decision.VETO),
            )

    def test_default_and_same_plan_are_always_safe(self):
        guard = self.make_guard()
        self.assertIs(guard.decide("1a", (0, 64)), Decision.ALLOW)

    def test_unguarded_arm_passes_through(self):
        guard = self.make_guard()
        # Hint set 34 has a regression label but is outside arms.
        self.assertIs(guard.decide("1a", (34, 64)), Decision.ALLOW)

    def test_cost_method_vetoes_regressions(self):
        # Unit weights sum to zero here: allow is the constant action
        # and the regressing extent becomes a blocking exception.
        cost = self.make_guard(method="cost", weighting="unit")
        self.assertIs(cost.decide("1a", (64, 64)), Decision.VETO)
        self.assertIs(cost.decide("4a", (64, 64)), Decision.ALLOW)

    def test_mismatched_dop_raises(self):
        guard = self.make_guard()
        with self.assertRaises(ValueError):
            guard.decide("1a", (64, 1))

    def test_unknown_query_raises(self):
        guard = self.make_guard()
        with self.assertRaises(KeyError):
            guard.decide("nope", (64, 64))


class FcaGuardValidationTest(unittest.TestCase):
    def make_runs(self):
        regressed = {
            query for query, (_, reg) in TRAIN_QUERY.items() if reg
        }
        frame = make_frame(list(TRAIN_QUERY), regressed)
        return FakeRuns(frame)

    def test_unknown_method(self):
        with self.assertRaises(ValueError):
            FcaGuard(self.make_runs(), ["1a"], method="nope")

    def test_unknown_weighting(self):
        with self.assertRaises(ValueError):
            FcaGuard(self.make_runs(), ["1a"], weighting="nope")

    def test_default_arm_rejected(self):
        with self.assertRaises(ValueError):
            FcaGuard(self.make_runs(), ["1a"], arms=(0, 64))

    def test_empty_and_duplicate_queries(self):
        with self.assertRaises(ValueError):
            FcaGuard(self.make_runs(), [])
        with self.assertRaises(ValueError):
            FcaGuard(self.make_runs(), ["1a", "1a"])

    def test_unknown_training_query(self):
        with self.assertRaises(ValueError):
            FcaGuard(self.make_runs(), ["1a", "zzz"])

    def test_mixed_dops_rejected(self):
        runs = [
            FakeRuns(
                make_frame(["1a"], {"1a"}), benchmark="J1"
            ),
            FakeRuns(
                make_frame(["1b"], {"1b"}), benchmark="J2", dop=16
            ),
        ]
        with self.assertRaises(ValueError):
            FcaGuard(runs, ["1a", "1b"])

    def test_duplicate_benchmark_rejected(self):
        runs = [
            FakeRuns(make_frame(["1a"], {"1a"}), benchmark="J1"),
            FakeRuns(make_frame(["1b"], {"1b"}), benchmark="J1"),
        ]
        with self.assertRaises(ValueError):
            FcaGuard(runs, ["1a", "1b"])


class FcaGuardMultiInstanceTest(unittest.TestCase):
    def test_queries_split_across_benchmarks(self):
        first = FakeRuns(
            make_frame(["1a", "2a", "3a"], {"1a", "2a", "3a"}),
            benchmark="B1",
        )
        second = FakeRuns(
            make_frame(["4a", "5a", "6a"], set()),
            benchmark="B2",
        )
        catalog = plan_catalog(["1a", "2a", "3a", "4a", "5a", "6a"])
        sql = {
            ("B1", "1a"): frozenset({A}),
            ("B1", "2a"): frozenset({A}),
            ("B1", "3a"): frozenset({A}),
            ("B2", "4a"): frozenset({B}),
            ("B2", "5a"): frozenset({B}),
            ("B2", "6a"): frozenset({B}),
        }
        with patch(
            "fcahbo.fca.load_plan_catalog", return_value=catalog
        ), patch(
            "fcahbo.fca.load_sql_attributes", return_value=sql
        ):
            guard = FcaGuard(
                [first, second],
                ["1a", "2a", "3a", "4a", "5a", "6a"],
                method="strict",
            )

        self.assertIs(guard.decide("1a", (64, 64)), Decision.VETO)
        self.assertIs(guard.decide("4a", (64, 64)), Decision.ALLOW)


class ArmConstantsTest(unittest.TestCase):
    def test_primary_arms(self):
        self.assertEqual(PRIMARY_ARMS, (64, 34, 98, 32))

    def test_custom8_arms_extend_the_primary_set(self):
        self.assertEqual(CUSTOM8_ARMS[:4], PRIMARY_ARMS)
        self.assertEqual(len(set(CUSTOM8_ARMS)), len(CUSTOM8_ARMS))


if __name__ == "__main__":
    unittest.main()