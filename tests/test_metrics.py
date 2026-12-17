import unittest

import numpy as np
import pandas as pd

from fcahbo.eval.metrics import performance_metrics
from fcahbo.eval.metrics import (
    guard_comparison_metrics,
    guard_metrics,
)

class PerformanceMetricsTest(unittest.TestCase):
    def test_r_b_degradation_and_geometric_mean(self):
        records = pd.DataFrame({
            "default_ms": [100.0, 100.0, 200.0, 100.0],
            "exec_ms": [50.0, 200.0, 200.0, 120.0],
        })

        result = performance_metrics(records)

        # q1: benefit 50.
        # q2: regression 100.
        # q3: no change.
        # q4: regression 20 and degradation at exactly 1.2x.
        self.assertEqual(result["R"], 120.0)
        self.assertEqual(result["B"], 50.0)
        self.assertEqual(result["degradation_queries"], 2)
        self.assertEqual(result["degradation_rate"], 0.5)
        self.assertEqual(result["regression_queries"], 2)
        self.assertEqual(result["benefit_queries"], 1)
        self.assertEqual(result["worst_rel_latency"], 2.0)

        expected_gm = np.exp(
            np.log([2.0, 0.5, 1.0, 100.0 / 120.0]).mean()
        )
        self.assertAlmostEqual(
            result["gm_speedup"],
            expected_gm,
        )

    def test_tail_latency_uses_linear_quantiles(self):
        records = pd.DataFrame({
            "default_ms": [40.0] * 4,
            "exec_ms": [10.0, 20.0, 30.0, 40.0],
        })

        result = performance_metrics(records)

        self.assertAlmostEqual(
            result["p95_latency_ms"],
            38.5,
        )
        self.assertAlmostEqual(
            result["p99_latency_ms"],
            39.7,
        )

    def test_empty_input_is_rejected(self):
        records = pd.DataFrame({
            "default_ms": [],
            "exec_ms": [],
        })

        with self.assertRaisesRegex(
            ValueError,
            "zero queries",
        ):
            performance_metrics(records)

    def test_nonpositive_latency_is_rejected(self):
        records = pd.DataFrame({
            "default_ms": [100.0],
            "exec_ms": [0.0],
        })

        with self.assertRaisesRegex(
            ValueError,
            "must be positive",
        ):
            performance_metrics(records)

class GuardMetricsTest(unittest.TestCase):
    def test_veto_abstention_and_false_veto_metrics(self):
        events = pd.DataFrame([
            {
                "decision": "veto",
                "label": "regression",
            },
            {
                "decision": "allow",
                "label": "improvement",
            },
            {
                "decision": "veto",
                "label": "improvement",
            },
            {
                "decision": "abstain",
                "label": "safe",
            },
            {
                "decision": "allow",
                "label": "regression",
            },
            {
                "decision": "abstain",
                "label": "improvement",
            },
        ])

        result = guard_metrics(events)

        self.assertEqual(result["guard_decisions"], 6)
        self.assertEqual(result["vetoed"], 2)
        self.assertEqual(result["abstained"], 2)
        self.assertEqual(result["regression_proposals"], 2)
        self.assertEqual(result["vetoed_regressions"], 1)
        self.assertEqual(result["beneficial_proposals"], 3)
        self.assertEqual(result["false_vetoes"], 2)

        self.assertEqual(result["veto_precision"], 0.5)
        self.assertEqual(result["veto_recall"], 0.5)
        self.assertEqual(
            result["false_veto_rate"],
            2 / 3,
        )
        self.assertEqual(
            result["abstention_rate"],
            2 / 6,
        )

    def test_empty_events_have_undefined_rates(self):
        result = guard_metrics(pd.DataFrame())

        self.assertEqual(result["guard_decisions"], 0)
        self.assertTrue(np.isnan(result["veto_precision"]))
        self.assertTrue(np.isnan(result["veto_recall"]))
        self.assertTrue(np.isnan(result["false_veto_rate"]))
        self.assertTrue(np.isnan(result["abstention_rate"]))


class GuardComparisonMetricsTest(unittest.TestCase):
    def test_removed_regression_and_kept_benefit(self):
        bare = pd.DataFrame({
            "query": ["q1", "q2"],
            "default_ms": [100.0, 100.0],
            "exec_ms": [150.0, 50.0],
        })
        guarded = pd.DataFrame({
            "query": ["q1", "q2"],
            "default_ms": [100.0, 100.0],
            "exec_ms": [100.0, 75.0],
        })

        result = guard_comparison_metrics(bare, guarded)

        self.assertEqual(result["bare_R"], 50.0)
        self.assertEqual(result["guarded_R"], 0.0)
        self.assertEqual(result["bare_B"], 50.0)
        self.assertEqual(result["guarded_B"], 25.0)
        self.assertEqual(result["removed_regression"], 1.0)
        self.assertEqual(result["kept_benefit"], 0.5)

    def test_rejects_unpaired_queries_in_either_table(self):
        records = pd.DataFrame({
            "query": ["q1", "q2"],
            "default_ms": [100.0, 100.0],
            "exec_ms": [100.0, 200.0],
        })
        subset = records.iloc[:1]
        for bare, guarded in [(records, subset), (subset, records)]:
            with self.assertRaisesRegex(ValueError, "different queries"):
                guard_comparison_metrics(bare, guarded)

    def test_zero_baseline_denominators_return_nan(self):
        bare = pd.DataFrame({
            "query": ["q1"],
            "default_ms": [100.0],
            "exec_ms": [100.0],
        })

        result = guard_comparison_metrics(bare, bare)

        self.assertTrue(np.isnan(result["removed_regression"]))
        self.assertTrue(np.isnan(result["kept_benefit"]))

if __name__ == "__main__":
    unittest.main()