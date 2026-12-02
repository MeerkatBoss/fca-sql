from pathlib import Path

import numpy as np
import pandas as pd

from fcahbo.eval.baselines import best_global_hint_policy
from fcahbo.eval.metrics import guard_comparison_metrics
from fcahbo.eval.offline import OfflineEvaluator, default_policy
from fcahbo.gbdt import GbdtSelector
from fcahbo.guards import GbdtRegressionGuard, UnseenFeatureGuard
from fcahbo.io.hbo import HboRuns
from fcahbo.io.splits import LehmannSplits
from fcahbo.policies import GuardedPolicy
from fcahbo.selectors import HeroLikeSelector


OUTPUT = Path(".tmp/job_dop64_all_splits")
DOP = 64


def bare_selector_policy(selector):
    def policy(query):
        return next(iter(selector.rank(query)), None)

    return policy


def oracle_choices(runs):
    choices = {}

    for query in runs.queries:
        best_hintset = None
        best_exec_ms = float("inf")

        for hintset in range(128):
            row = runs.get(query, hintset)

            if bool(row["timed_out"]):
                continue

            exec_ms = float(row["exec_ms"])
            if exec_ms < best_exec_ms:
                best_hintset = hintset
                best_exec_ms = exec_ms

        if best_hintset is None:
            raise ValueError(f"No finished Oracle run for {query}")

        choices[query] = (best_hintset, DOP)

    return choices


def split_type(split_name):
    if split_name.startswith("base_query"):
        return "base_query"
    if split_name.startswith("random"):
        return "random"
    return "leave_one_out"


def candidate_text(candidate):
    if candidate is None:
        return None
    return f"{candidate[0]}:{candidate[1]}"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    runs = HboRuns(
        root="datasets/hbo_bench",
        benchmark="JOB",
        dop=DOP,
    )
    splits = LehmannSplits(
        root="datasets/lehmann",
        workload="job",
    )
    evaluator = OfflineEvaluator(runs)
    oracle = oracle_choices(runs)

    assert len(splits.split_names) == 9

    summaries = []
    all_records = []
    all_events = []
    comparisons = []

    for split_name in splits.split_names:
        train = splits.queries(split_name, "train")
        test = splits.queries(split_name, "test")

        gbdt_selector = GbdtSelector(runs, train)
        gbdt_guard = GbdtRegressionGuard(runs, train)
        unseen_guard = UnseenFeatureGuard(runs, train)

        policies = {
            "default": default_policy,
            "oracle": lambda query: oracle[query],
            "best_global": best_global_hint_policy(runs, train),
            "hero_like": bare_selector_policy(
                HeroLikeSelector(runs, train)
            ),
            "gbdt": bare_selector_policy(gbdt_selector),
            # Main result: veto -> default plan (never worse than bare).
            "gbdt+gbdt_guard": GuardedPolicy(
                gbdt_selector, gbdt_guard, mode="strict"
            ),
            "gbdt+unseen_guard": GuardedPolicy(
                gbdt_selector, unseen_guard, mode="strict"
            ),
            # Ablation: veto -> next ranked candidate.
            "gbdt+gbdt_guard[next]": GuardedPolicy(
                gbdt_selector, gbdt_guard, mode="strict", on_veto="next"
            ),
            "gbdt+unseen_guard[next]": GuardedPolicy(
                gbdt_selector, unseen_guard, mode="strict", on_veto="next"
            ),
        }

        gbdt_records = None

        for policy_name, policy in policies.items():
            metrics = evaluator.evaluate(policy, test)

            summaries.append({
                "split_type": split_type(split_name),
                "split": split_name,
                "policy": policy_name,
                **metrics,
            })

            records = evaluator.records_.copy()
            records.insert(0, "policy", policy_name)
            records.insert(0, "split", split_name)

            records["proposed"] = records["proposed"].map(
                candidate_text
            )
            records["final"] = records["final"].map(
                candidate_text
            )
            all_records.append(records)

            if policy_name == "gbdt":
                gbdt_records = evaluator.records_.copy()

            if not evaluator.events_.empty:
                events = evaluator.events_.copy()
                events.insert(0, "policy", policy_name)
                events.insert(0, "split", split_name)
                events["candidate"] = events["candidate"].map(
                    candidate_text
                )
                all_events.append(events)

            if policy_name.startswith("gbdt+"):
                assert gbdt_records is not None

                comparison = guard_comparison_metrics(
                    gbdt_records,
                    evaluator.records_,
                )
                comparisons.append({
                    "split_type": split_type(split_name),
                    "split": split_name,
                    "policy": policy_name,
                    **comparison,
                })

            print(
                f"{split_name:30s} {policy_name:22s} "
                f"boost={metrics['e2e_boost']:+.4f} "
                f"R={metrics['R']:.3f} "
                f"B={metrics['B']:.3f} "
                f"GM={metrics['gm_speedup']:.4f}"
            )

    summary_frame = pd.DataFrame(summaries)
    record_frame = pd.concat(all_records, ignore_index=True)
    comparison_frame = pd.DataFrame(comparisons)

    summary_frame.to_parquet(
        OUTPUT / "summary.parquet",
        index=False,
    )
    record_frame.to_parquet(
        OUTPUT / "query_decisions.parquet",
        index=False,
    )
    comparison_frame.to_parquet(
        OUTPUT / "guard_comparisons.parquet",
        index=False,
    )

    if all_events:
        event_frame = pd.concat(all_events, ignore_index=True)
    else:
        event_frame = pd.DataFrame()

    event_frame.to_parquet(
        OUTPUT / "guard_events.parquet",
        index=False,
    )

    metric_columns = [
        "workload_ms",
        "e2e_boost",
        "boost_of_optimum",
        "R",
        "B",
        "gm_speedup",
        "p95_latency_ms",
        "p99_latency_ms",
        "degradation_rate",
        "timeout_rate",
    ]

    grouped = (
        summary_frame
        .groupby(["split_type", "policy"])[metric_columns]
        .agg(["mean", "std"])
    )
    grouped.columns = [
        f"{metric}_{stat}"
        for metric, stat in grouped.columns
    ]
    grouped = grouped.reset_index()
    grouped.to_parquet(
        OUTPUT / "grouped_summary.parquet",
        index=False,
    )

    print("\nGuard comparisons:")
    print(
        comparison_frame[
            [
                "split_type",
                "split",
                "policy",
                "removed_regression",
                "kept_benefit",
            ]
        ].to_string(index=False)
    )

    print(f"\nSaved results to: {OUTPUT}")
    print(
        f"Policies: {summary_frame['policy'].nunique()}, "
        f"splits: {summary_frame['split'].nunique()}, "
        f"summary rows: {len(summary_frame)}"
    )

    assert summary_frame["split"].nunique() == 9
    assert len(summary_frame) == 9 * 9
    assert len(comparison_frame) == 9 * 4

    print("ALL NINE SPLIT EVALUATIONS PASSED")


if __name__ == "__main__":
    main()