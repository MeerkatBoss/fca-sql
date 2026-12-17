"""Split construction, paired bootstrap, and the run -> report pipeline."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from _hbo_synthetic import synthetic_raw

from fcahbo.eval.report import build, markdown
from fcahbo.eval.run import run
from fcahbo.eval.stats import paired_bootstrap
from fcahbo.io.hbo import HboWorkload
from fcahbo.io.splits import (
    SplitSet,
    cross_benchmark_split,
    hero_rule_random_splits,
    split_family,
    structure_disjoint_splits,
)


class SplitFamilyTest(unittest.TestCase):
    def test_names(self):
        self.assertEqual(split_family("random_split_2"), "random")
        self.assertEqual(split_family("leave_one_out_split_1"), "leave_one_out")
        self.assertEqual(split_family("hero_random_7"), "hero_random")
        self.assertEqual(split_family("hero_fast_to_slow"), "hero_fast_to_slow")


class SplitSetTest(unittest.TestCase):
    def frame(self, rows):
        return pd.DataFrame(rows, columns=["split", "set", "query"])

    def test_rejects_overlap_and_missing_side(self):
        with self.assertRaises(ValueError):
            SplitSet(self.frame([("s_0", "train", "a"), ("s_0", "test", "a")]))
        with self.assertRaises(ValueError):
            SplitSet(self.frame([("s_0", "train", "a")]))

    def test_natural_order_and_subset(self):
        rows = [(f"s_{i}", side, f"{side}{i}") for i in (10, 2, 1) for side in ("train", "test")]
        splits = SplitSet(self.frame(rows))
        self.assertEqual(splits.split_names, ("s_1", "s_2", "s_10"))
        self.assertEqual(splits.subset(["s_2"]).split_names, ("s_2",))


class GeneratedSplitsTest(unittest.TestCase):
    def test_structure_disjoint_never_shares_a_structure(self):
        signatures = {f"q{i}": ("S", i % 7) for i in range(30)}
        splits = structure_disjoint_splits(signatures, folds=5)
        tested = []
        for name in splits.split_names:
            train = {signatures[q] for q in splits.queries(name, "train")}
            test = {signatures[q] for q in splits.queries(name, "test")}
            self.assertFalse(train & test)
            tested += splits.queries(name, "test")
        self.assertEqual(sorted(tested), sorted(signatures))  # every query tested once

    def test_cross_benchmark_parts(self):
        signatures = {"j1": "A", "j2": "B", "s1": "A", "s2": "C"}
        splits = cross_benchmark_split(["j1", "j2"], ["s1", "s2"], signatures)
        self.assertEqual(splits.parts("job_to_sq"), {"s1": "in_distribution", "s2": "ood"})

    def test_hero_rule_is_deterministic_and_half(self):
        queries = [f"q{i}" for i in range(22)]
        a = hero_rule_random_splits(queries, [3], "x")
        b = hero_rule_random_splits(list(reversed(queries)), [3], "x")
        self.assertEqual(a.queries("x_3", "test"), b.queries("x_3", "test"))
        self.assertEqual(len(a.queries("x_3", "train")), 11)


class BootstrapTest(unittest.TestCase):
    def test_estimate_is_mean_of_split_deltas(self):
        default = np.array([10.0, 10.0])
        strata = [
            (np.array([5.0, 5.0]), default, default),    # boost 0.5
            (np.array([10.0, 10.0]), default, default),  # boost 0.0
        ]
        result = paired_bootstrap(strata, resamples=500)
        self.assertAlmostEqual(result.estimate, 0.25)

    def test_identical_policies_give_zero_interval(self):
        a = np.array([1.0, 2.0, 3.0])
        result = paired_bootstrap([(a, a, a + 1)], resamples=200)
        self.assertEqual((result.estimate, result.low, result.high), (0.0, 0.0, 0.0))
        self.assertFalse(result.excludes_zero)

    def test_clear_improvement_excludes_zero(self):
        rng = np.random.default_rng(1)
        default = rng.uniform(50, 100, size=40)
        result = paired_bootstrap([(default * 0.5, default, default)], resamples=1000)
        self.assertTrue(result.excludes_zero)
        self.assertAlmostEqual(result.estimate, 0.5)

    def test_bad_input(self):
        with self.assertRaises(ValueError):
            paired_bootstrap([])
        with self.assertRaises(ValueError):
            paired_bootstrap([(np.ones(2), np.ones(3), np.ones(2))])


class RunAndReportTest(unittest.TestCase):
    def test_run_then_report(self):
        queries = tuple(f"q{i}" for i in range(8))
        overrides = {(q, 64, 64): {"exec_ms": 30.0} for q in queries[:4]}
        workload = HboWorkload(frame=synthetic_raw(queries=queries, dops=(64,), overrides=overrides), dops=64)
        frame = pd.DataFrame(
            [("fam_0", "train", q) for q in queries[:6]] + [("fam_0", "test", q) for q in queries[6:]]
            + [("fam_1", "train", q) for q in queries[2:]] + [("fam_1", "test", q) for q in queries[:2]],
            columns=["split", "set", "query"],
        )
        splits = SplitSet(frame)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run(workload, splits, root / "item" / "seed0", selectors=["gbdt"],
                bare_selectors=[], guards=["gbdt_guard"], verbose=False)
            report, parts = build(root, resamples=200)

        self.assertEqual(set(report["family"]), {"fam"})
        self.assertEqual(
            set(report["policy"]),
            {"default", "oracle", "best_global", "gbdt", "gbdt+gbdt_guard", "gbdt+gbdt_guard[next]"},
        )
        row = report.set_index("policy").loc["default"]
        self.assertEqual((row["splits"], row["test_queries"]), (2, 4))
        self.assertEqual(row["vs_default"], 0.0)

        oracle = report.set_index("policy").loc["oracle"]
        self.assertGreater(oracle["vs_default"], 0)
        self.assertTrue(parts.empty)
        self.assertIn("## item · fam", markdown(report, parts, None))


if __name__ == "__main__":
    unittest.main()


class SuiteResumeTest(unittest.TestCase):
    def args(self, output, **changes):
        import argparse

        values = dict(
            items=["job_lehmann"], dops=[1, 16, 64], selectors=["gbdt"], bare_selectors=[],
            guards=["gbdt_guard"], seeds=[0], max_splits=None, include_planning=False,
            threshold=1.2, data="d", lehmann="l", hero="h", output=output, no_report=True,
            resamples=100, force=False,
        )
        values.update(changes)
        return argparse.Namespace(**values)

    def test_same_settings_resume_and_merge_seeds(self):
        import json

        from fcahbo.eval.suite import _config

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "suite.json").write_text(json.dumps(_config(self.args(out))))
            (out / "job_lehmann" / "seed0").mkdir(parents=True)
            (out / "job_lehmann" / "seed0" / "summary.parquet").write_text("x")

            config = _config(self.args(out, seeds=[1, 2], items=["sq_hero_random"]))
            self.assertEqual(config["seeds"], [0, 1, 2])
            self.assertEqual(config["items"], ["job_lehmann", "sq_hero_random"])

    def test_changed_settings_are_refused_unless_forced(self):
        import json

        from fcahbo.eval.suite import _config

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "suite.json").write_text(json.dumps(_config(self.args(out))))
            (out / "job_lehmann" / "seed0").mkdir(parents=True)
            (out / "job_lehmann" / "seed0" / "summary.parquet").write_text("x")

            with self.assertRaises(SystemExit):
                _config(self.args(out, dops=[64]))
            _config(self.args(out, dops=[64], force=True))  # allowed with --force
