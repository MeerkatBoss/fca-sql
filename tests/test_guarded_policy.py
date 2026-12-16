import itertools
import unittest

from fcahbo.policies import (
    Decision,
    GuardedPolicy,
)


A = (1, 64)
B = (2, 64)


class ToySelector:
    def __init__(self, candidates):
        self.candidates = candidates

    def rank(self, query):
        return list(self.candidates)


class ToyGuard:
    def __init__(self, decisions):
        self.decisions = decisions
        self.calls = []

    def decide(self, query, candidate):
        self.calls.append((query, candidate))
        return self.decisions[candidate]


class GuardedPolicyTest(unittest.TestCase):
    def test_strict_allow_returns_candidate_and_record(self):
        guard = ToyGuard({A: Decision.ALLOW})
        policy = GuardedPolicy(
            ToySelector([A, B]),
            guard,
            mode="strict",
        )

        record = policy.decide("q")

        self.assertEqual(record.query, "q")
        self.assertEqual(record.proposed, A)
        self.assertEqual(record.decision, Decision.ALLOW)
        self.assertEqual(record.final, A)
        self.assertEqual(record.reason, "allow")
        self.assertEqual(len(record.events), 1)

    def test_strict_veto_tries_next_candidate(self):
        guard = ToyGuard({
            A: Decision.VETO,
            B: Decision.ALLOW,
        })
        policy = GuardedPolicy(
            ToySelector([A, B]),
            guard,
            mode="strict",
            on_veto="next",
        )

        record = policy.decide("q")

        self.assertEqual(record.final, B)
        self.assertEqual(record.proposed, A)
        self.assertEqual(record.decision, Decision.VETO)
        self.assertEqual(record.n_vetoed, 1)
        self.assertEqual(record.final_rank, 1)
        self.assertEqual(
            [(event.candidate, event.decision)
             for event in record.events],
            [
                (A, Decision.VETO),
                (B, Decision.ALLOW),
            ],
        )

    def test_strict_abstain_falls_back_to_default_immediately(self):
        guard = ToyGuard({
            A: Decision.ABSTAIN,
            B: Decision.ALLOW,
        })
        policy = GuardedPolicy(
            ToySelector([A, B]),
            guard,
            mode="strict",
        )

        record = policy.decide("q")

        self.assertIsNone(record.final)
        self.assertEqual(record.proposed, A)
        self.assertEqual(record.decision, Decision.ABSTAIN)
        self.assertEqual(
            record.reason,
            "abstain_fallback_to_default",
        )
        self.assertEqual(len(record.events), 1)

        self.assertEqual(guard.calls, [("q", A)])

    def test_strict_all_vetoes_fall_back_to_default(self):
        guard = ToyGuard({
            A: Decision.VETO,
            B: Decision.VETO,
        })
        policy = GuardedPolicy(
            ToySelector([A, B]),
            guard,
            mode="strict",
            on_veto="next",
        )

        record = policy.decide("q")

        self.assertIsNone(record.final)
        self.assertEqual(record.proposed, A)
        self.assertEqual(record.decision, Decision.VETO)
        self.assertEqual(record.n_vetoed, 2)
        self.assertEqual(record.reason, "all_candidates_vetoed")
        self.assertEqual(len(record.events), 2)

    def test_veto_only_abstain_runs_candidate(self):
        guard = ToyGuard({A: Decision.ABSTAIN})
        policy = GuardedPolicy(
            ToySelector([A]),
            guard,
            mode="veto_only",
        )

        record = policy.decide("q")

        self.assertEqual(record.final, A)
        self.assertEqual(record.decision, Decision.ABSTAIN)
        self.assertEqual(
            record.reason,
            "abstain_allowed_in_veto_only",
        )

    def test_veto_only_veto_tries_next_candidate(self):
        guard = ToyGuard({
            A: Decision.VETO,
            B: Decision.ALLOW,
        })
        policy = GuardedPolicy(
            ToySelector([A, B]),
            guard,
            mode="veto_only",
            on_veto="next",
        )

        record = policy.decide("q")

        self.assertEqual(record.final, B)
        self.assertEqual(len(record.events), 2)

    def test_empty_ranking_falls_back_to_default(self):
        policy = GuardedPolicy(
            ToySelector([]),
            ToyGuard({}),
            mode="strict",
        )

        record = policy.decide("q")

        self.assertIsNone(record.proposed)
        self.assertIsNone(record.decision)
        self.assertIsNone(record.final)
        self.assertEqual(record.reason, "no_candidates")
        self.assertEqual(record.events, ())

    def test_invalid_guard_decision_raises(self):
        policy = GuardedPolicy(
            ToySelector([A]),
            ToyGuard({A: "allow"}),
            mode="strict",
        )

        with self.assertRaisesRegex(
            TypeError,
            "must return Decision",
        ):
            policy.decide("q")

    def test_call_remains_compatible_with_evaluator(self):
        policy = GuardedPolicy(
            ToySelector([A]),
            ToyGuard({A: Decision.ALLOW}),
            mode="strict",
        )

        self.assertEqual(policy("q"), A)

    def test_veto_falls_back_to_default_without_trying_next(self):
        guard = ToyGuard({A: Decision.VETO, B: Decision.ALLOW})
        policy = GuardedPolicy(ToySelector([A, B]), guard, mode="strict")

        record = policy.decide("q")

        self.assertIsNone(record.final)
        self.assertEqual(record.proposed, A)
        self.assertEqual(record.decision, Decision.VETO)
        self.assertEqual(record.reason, "veto_fallback_to_default")
        self.assertEqual(guard.calls, [("q", A)])

    def test_default_on_veto_never_runs_a_lower_ranked_candidate(self):
        # Invariant: with on_veto="default" the guarded choice is either the
        # selector's top-1 candidate or the default plan, so it cannot
        # introduce a regression that the bare selector did not have.
        for mode in ("strict", "veto_only"):
            for verdicts in itertools.product(Decision, repeat=3):
                c = [(1, 64), (2, 64), (3, 64)]
                guard = ToyGuard(dict(zip(c, verdicts)))
                policy = GuardedPolicy(ToySelector(c), guard, mode=mode)
                self.assertIn(policy("q"), (None, c[0]), (mode, verdicts))

    def test_top1_allow_has_rank_zero_and_no_vetoes(self):
        policy = GuardedPolicy(
            ToySelector([A, B]), ToyGuard({A: Decision.ALLOW})
        )

        record = policy.decide("q")

        self.assertEqual(record.final_rank, 0)
        self.assertEqual(record.n_vetoed, 0)

    def test_unknown_on_veto_is_rejected(self):
        with self.assertRaises(ValueError):
            GuardedPolicy(ToySelector([A]), ToyGuard({}), on_veto="skip")


if __name__ == "__main__":
    unittest.main()