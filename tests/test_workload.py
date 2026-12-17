import unittest

import numpy as np
import pandas as pd

from _hbo_synthetic import synthetic_raw

from fcahbo.io.hbo import HboRuns, HboWorkload
from fcahbo.workload import (
    CENSORED,
    IMPROVEMENT,
    REGRESSION,
    SAFE,
    Workload,
    assign_labels,
    check_queries,
    validate_frame,
)


class AssignLabelsTest(unittest.TestCase):
    def labels(self, effective, timed_out, default=100.0, threshold=1.2):
        n = len(effective)
        return assign_labels(
            pd.Series(effective, dtype=float),
            pd.Series([default] * n, dtype=float),
            pd.Series(timed_out),
            threshold,
        ).tolist()

    def test_finished_runs(self):
        self.assertEqual(
            self.labels([120.0, 119.9, 100.0, 83.4, 83.3], [False] * 5),
            [REGRESSION, SAFE, SAFE, SAFE, IMPROVEMENT],
        )

    def test_timeouts_regress_only_when_the_bound_is_high_enough(self):
        self.assertEqual(
            self.labels([200.0, 120.0, 119.0, 50.0], [True] * 4),
            [REGRESSION, REGRESSION, CENSORED, CENSORED],
        )

    def test_threshold_is_configurable(self):
        self.assertEqual(
            self.labels([150.0, 199.0, 200.0, 50.0], [False] * 4, threshold=2.0),
            [SAFE, SAFE, REGRESSION, IMPROVEMENT],
        )

    def test_threshold_must_exceed_one(self):
        with self.assertRaises(ValueError):
            self.labels([1.0], [False], threshold=1.0)


class HboWorkloadTest(unittest.TestCase):
    def make(self, raw=None, **kwargs):
        raw = synthetic_raw() if raw is None else raw
        kwargs.setdefault("dops", (16, 64))
        return HboWorkload(frame=raw, **kwargs)

    def test_satisfies_protocol_and_frame_contract(self):
        workload = self.make()
        self.assertIsInstance(workload, Workload)
        validate_frame(workload.frame)

    def test_candidates_span_all_dops_and_default_is_hint0_at_default_dop(self):
        workload = self.make()
        candidates = workload.candidates("qa")

        self.assertEqual(len(candidates), 256)
        self.assertEqual(candidates[0], (0, 16))
        self.assertEqual(candidates[128], (0, 64))
        self.assertEqual(workload.default_candidate("qa"), (0, 64))
        self.assertEqual(workload.outcome("qa", None).candidate, (0, 64))

        defaults = workload.frame.loc[workload.frame["is_default"], "candidate"]
        self.assertEqual(sorted(defaults), [(0, 64), (0, 64)])

    def test_default_dop_is_64_when_loaded_and_configurable(self):
        self.assertEqual(self.make().default_dop, 64)
        self.assertEqual(self.make(default_dop=16).default_dop, 16)
        with self.assertRaises(ValueError):
            self.make(default_dop=1)

    def test_labels_are_relative_to_the_workload_default(self):
        raw = synthetic_raw(default_ms={("qa", 16): 50.0, ("qa", 64): 100.0})
        workload = self.make(raw)

        # hintset 0 at dop 16 runs 50 ms: an improvement over the dop-64 default,
        # although the parquet labels it safe (it is the dop-16 default).
        outcome = workload.outcome("qa", (0, 16))
        self.assertEqual(outcome.label, IMPROVEMENT)
        self.assertAlmostEqual(outcome.rel_latency, 0.5)
        self.assertFalse(outcome.is_default)

        raw_label = raw.loc[
            (raw["query"] == "qa") & (raw["dop"] == 16) & (raw["hintset"] == 0),
            "label",
        ].item()
        self.assertEqual(raw_label, SAFE)

    def test_timeout_bound_uses_same_dop_default_and_can_be_censored(self):
        raw = synthetic_raw(
            default_ms={("qa", 16): 50.0, ("qa", 64): 100.0},
            overrides={
                ("qa", 16, 5): {"timed_out": True},
                ("qa", 64, 5): {"timed_out": True},
            },
        )
        workload = self.make(raw)

        censored = workload.outcome("qa", (5, 16))
        self.assertTrue(censored.timed_out)
        self.assertIsNone(censored.exec_ms)
        self.assertAlmostEqual(censored.effective_ms, 100.0)  # 2 x 50 ms
        self.assertEqual(censored.label, CENSORED)            # 1.0x < 1.2x

        regressed = workload.outcome("qa", (5, 64))
        self.assertAlmostEqual(regressed.effective_ms, 200.0)
        self.assertEqual(regressed.label, REGRESSION)

    def test_same_plan_is_relative_to_the_workload_default(self):
        workload = self.make()
        self.assertTrue(workload.row("qa", (1, 64))["same_plan_as_default"])
        # Same hintset at the other dop has its own (dop-16) plan.
        self.assertFalse(workload.row("qa", (1, 16))["same_plan_as_default"])

    def test_identical_plan_at_another_dop_is_not_the_default_plan(self):
        raw = synthetic_raw()
        default_plan = raw.loc[
            (raw["query"] == "qa") & (raw["dop"] == 64) & (raw["hintset"] == 0),
            "plan_id",
        ].item()
        mask = (raw["query"] == "qa") & (raw["dop"] == 16) & (raw["hintset"] == 4)
        raw.loc[mask, "plan_id"] = default_plan

        workload = self.make(raw)
        row = workload.row("qa", (4, 16))
        self.assertEqual(row["plan_id"], default_plan)
        self.assertFalse(row["same_plan_as_default"])

    def test_single_dop_matches_parquet_labels(self):
        raw = synthetic_raw(
            dops=(64,),
            overrides={("qb", 64, 9): {"timed_out": True}},
        )
        workload = self.make(raw, dops=64)
        expected = raw.sort_values(["query", "dop", "hintset"])
        np.testing.assert_array_equal(
            workload.frame["label"].to_numpy(), expected["label"].to_numpy()
        )
        np.testing.assert_array_equal(
            workload.frame["same_plan_as_default"].to_numpy(),
            expected["same_plan_as_default"].to_numpy(),
        )
        np.testing.assert_allclose(
            workload.frame["rel_latency"].to_numpy(),
            expected["rel_latency"].fillna(2.0).to_numpy(),
        )

    def test_hbo_runs_keeps_the_single_dop_accessors(self):
        runs = HboRuns.__new__(HboRuns)
        HboWorkload.__init__(runs, frame=synthetic_raw(dops=(64,)), dops=64)
        self.assertEqual((runs.benchmark, runs.dop), ("JOB", 64))
        self.assertEqual(runs.default("qa")["candidate"], (0, 64))
        self.assertEqual(runs.get("qa", 7)["hintset"], 7)

    def test_rejects_bad_candidates_and_queries(self):
        workload = self.make()
        with self.assertRaises(ValueError):
            workload.outcome("qa", (0, 1))      # dop not loaded
        with self.assertRaises(ValueError):
            workload.outcome("qa", (128, 64))   # hintset out of range
        with self.assertRaises(TypeError):
            workload.outcome("qa", 5)           # not a (hintset, dop) tuple
        with self.assertRaises(KeyError):
            workload.outcome("nope", (0, 64))

    def test_requires_all_hint_sets_for_every_dop(self):
        raw = synthetic_raw()
        raw = raw.drop(raw.index[(raw["dop"] == 16) & (raw["hintset"] == 3)][0])
        with self.assertRaises(ValueError):
            self.make(raw)

    def test_rejects_query_name_collisions_across_benchmarks(self):
        raw = pd.concat(
            [synthetic_raw(benchmark="JOB"), synthetic_raw(benchmark="SQ")],
            ignore_index=True,
        )
        with self.assertRaises(ValueError):
            self.make(raw, benchmarks=("JOB", "SQ"))

    def test_combines_benchmarks(self):
        raw = pd.concat(
            [
                synthetic_raw(queries=("1a",), benchmark="JOB"),
                synthetic_raw(queries=("q1_x",), benchmark="SQ"),
            ],
            ignore_index=True,
        )
        workload = self.make(raw, benchmarks=("JOB", "SQ"))
        self.assertEqual(workload.queries, ("1a", "q1_x"))


class CheckQueriesTest(unittest.TestCase):
    def test_validation(self):
        workload = HboWorkload(frame=synthetic_raw(), dops=(16, 64))
        self.assertEqual(check_queries(workload, ["qa"], "Training"), ("qa",))
        for bad in ([], ["qa", "qa"], ["zz"]):
            with self.assertRaises(ValueError):
                check_queries(workload, bad, "Training")


if __name__ == "__main__":
    unittest.main()
