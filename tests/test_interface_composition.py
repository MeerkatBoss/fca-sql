"""Context passing, SelectorPolicy, evaluator planning time and censored runs."""

import unittest

from _hbo_synthetic import synthetic_raw

from fcahbo.eval.baselines import best_global_hint_policy
from fcahbo.eval.offline import OfflineEvaluator, default_policy
from fcahbo.io.hbo import HboWorkload
from fcahbo.policies import (
    AllowAll,
    CandidateContext,
    Decision,
    GuardedPolicy,
    SelectorPolicy,
    accepts_context,
    ranked_with_context,
)


A, B, C = (1, 64), (2, 64), (3, 64)


class ScoredSelector:
    def __init__(self, scored):
        self.scored = scored  # list of (candidate, score)

    def rank_with_context(self, query):
        return [
            (c, CandidateContext(rank=i, score=s, score_kind="toy"))
            for i, (c, s) in enumerate(self.scored)
        ]

    def rank(self, query):
        return [c for c, _ in self.scored]


class PlainSelector:
    def __init__(self, candidates):
        self.candidates = candidates

    def rank(self, query):
        return list(self.candidates)


class ContextGuard:
    def __init__(self, veto_above):
        self.veto_above = veto_above
        self.seen = []

    def decide(self, query, candidate, context=None):
        self.seen.append(context)
        if context is not None and context.score > self.veto_above:
            return Decision.VETO
        return Decision.ALLOW


class LegacyGuard:
    def __init__(self):
        self.calls = 0

    def decide(self, query, candidate):
        self.calls += 1
        return Decision.ALLOW


class ContextPassingTest(unittest.TestCase):
    def test_accepts_context_detection(self):
        self.assertTrue(accepts_context(ContextGuard(0)))
        self.assertTrue(accepts_context(AllowAll()))
        self.assertFalse(accepts_context(LegacyGuard()))

    def test_scores_reach_the_guard(self):
        guard = ContextGuard(veto_above=5.0)
        policy = GuardedPolicy(
            ScoredSelector([(A, 9.0), (B, 1.0)]), guard, on_veto="next"
        )
        record = policy.decide("q")

        self.assertEqual(record.final, B)
        self.assertEqual(record.final_rank, 1)
        self.assertEqual([c.score for c in guard.seen], [9.0, 1.0])
        self.assertEqual(record.events[0].context.score_kind, "toy")

    def test_legacy_two_argument_guard_still_works(self):
        guard = LegacyGuard()
        record = GuardedPolicy(PlainSelector([A]), guard).decide("q")
        self.assertEqual(record.final, A)
        self.assertEqual(guard.calls, 1)

    def test_plain_selector_gets_rank_only_context(self):
        pairs = list(ranked_with_context(PlainSelector([A, B]), "q"))
        self.assertEqual([c.rank for _, c in pairs], [0, 1])
        self.assertIsNone(pairs[0][1].score)

    def test_wrong_ranks_are_rejected(self):
        class Broken:
            def rank_with_context(self, query):
                return [(A, CandidateContext(rank=1))]

        with self.assertRaises(ValueError):
            list(ranked_with_context(Broken(), "q"))

    def test_max_candidates_limits_next(self):
        guard = ContextGuard(veto_above=0.0)
        policy = GuardedPolicy(
            ScoredSelector([(A, 1.0), (B, 1.0), (C, 1.0)]),
            guard,
            on_veto="next",
            max_candidates=2,
        )
        record = policy.decide("q")
        self.assertIsNone(record.final)
        self.assertEqual(len(record.events), 2)
        self.assertEqual(record.reason, "all_candidates_vetoed")

    def test_allow_all_equals_bare_selector(self):
        selector = PlainSelector([B, A])
        self.assertEqual(
            GuardedPolicy(selector, AllowAll())("q"), SelectorPolicy(selector)("q")
        )

    def test_selector_policy_records(self):
        record = SelectorPolicy(ScoredSelector([(B, 2.0)])).decide("q")
        self.assertEqual((record.final, record.final_rank), (B, 0))
        self.assertEqual(record.reason, "selector_top1")

        empty = SelectorPolicy(PlainSelector([])).decide("q")
        self.assertIsNone(empty.final)
        self.assertEqual(empty.reason, "no_candidates")


class EvaluatorTest(unittest.TestCase):
    def setUp(self):
        raw = synthetic_raw(
            default_ms={("qa", 16): 50.0, ("qa", 64): 100.0},
            overrides={
                ("qa", 16, 5): {"timed_out": True},
                ("qa", 64, 2): {"exec_ms": 40.0},  # a real improvement
            },
        )
        self.workload = HboWorkload(frame=raw, dops=(16, 64))

    def test_policies_may_choose_any_dop(self):
        evaluator = OfflineEvaluator(self.workload)
        metrics = evaluator.evaluate(lambda q: (0, 16), ["qa"])
        self.assertAlmostEqual(metrics["workload_ms"], 50.0)
        self.assertAlmostEqual(metrics["e2e_boost"], 0.5)

    def test_censored_choice_is_flagged_not_counted_as_speedup_silently(self):
        evaluator = OfflineEvaluator(self.workload)
        metrics = evaluator.evaluate(lambda q: (5, 16), ["qa"])
        self.assertEqual(metrics["censored_rate"], 1.0)
        self.assertEqual(metrics["timeout_rate"], 1.0)
        self.assertTrue(metrics["timeout_runtime_is_lower_bound"])
        self.assertEqual(evaluator.records_["label"].item(), "censored")

    def test_oracle_ignores_timeouts_and_searches_all_dops(self):
        evaluator = OfflineEvaluator(self.workload)
        oracle = evaluator.oracle_policy()
        self.assertEqual(oracle("qa"), (2, 64))   # 40 ms beats the 50 ms dop-16 default
        self.assertEqual(oracle("qb"), (0, 16))   # equal defaults: first in frame order

    def test_planning_time_is_added_to_every_side(self):
        plain = OfflineEvaluator(self.workload).evaluate(default_policy, ["qa"])
        with_planning = OfflineEvaluator(
            self.workload, include_planning=True
        ).evaluate(default_policy, ["qa"])

        default_planning = self.workload.outcome("qa", None).planning_ms
        self.assertAlmostEqual(
            with_planning["default_ms"], plain["default_ms"] + default_planning
        )
        self.assertTrue(with_planning["planning_included"])
        self.assertEqual(with_planning["e2e_boost"], 0.0)

    def test_planning_time_changes_the_oracle_cost(self):
        evaluator = OfflineEvaluator(self.workload, include_planning=True)
        metrics = evaluator.evaluate(evaluator.oracle_policy(), ["qa"])
        row = self.workload.row("qa", (2, 64))
        self.assertAlmostEqual(metrics["oracle_ms"], 40.0 + row["planning_ms"])

    def test_unknown_candidate_is_an_error(self):
        evaluator = OfflineEvaluator(self.workload)
        with self.assertRaises(ValueError):
            evaluator.evaluate(lambda q: (0, 1), ["qa"])

    def test_best_global_over_dop_candidates(self):
        policy = best_global_hint_policy(self.workload, ["qa", "qb"])
        # (2, 64): qa 40 ms + qb 102 ms = 142 beats (0, 16): 50 + 100 = 150.
        self.assertEqual(policy("qa"), (2, 64))


if __name__ == "__main__":
    unittest.main()
