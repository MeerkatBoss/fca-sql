from collections.abc import Callable, Iterable
from typing import TypeAlias

import pandas as pd

from fcahbo.io.hbo import HboRuns
from .metrics import guard_metrics, performance_metrics

Policy: TypeAlias = Callable[[str], tuple[int, int] | None]

def default_policy(_query: str) -> None:
    """None means run the default plan, as specified in proposal.md."""
    return None


class OfflineEvaluator:
    def __init__(self, runs: HboRuns) -> None:
        self.runs = runs
        self._oracle_choices: dict[str, tuple[int, int]] = {}
        self._oracle_ms: dict[str, float] = {}

        for query, group in runs.frame.groupby("query", sort=True):
            finished = group.loc[
                ~group["timed_out"] & group["exec_ms"].notna()
            ]
            if finished.empty:
                raise ValueError(f"No finished run for {query}")

            # Deterministic tie-breaking: lowest hintset wins.
            best = finished.sort_values(
                ["exec_ms", "hintset"],
                kind="stable",
            ).iloc[0]

            self._oracle_choices[query] = (
                int(best["hintset"]),
                runs.dop,
            )
            self._oracle_ms[query] = float(best["exec_ms"])

    def oracle_policy(self) -> Policy:
        """Return the best finished hint set for each evaluation query."""
        choices = self._oracle_choices.copy()
        return lambda query: choices[query]

    def evaluate(
        self,
        policy: Policy,
        split: Iterable[str] | None = None,
    ) -> dict[str, float | int | bool]:
        queries = self.runs.queries if split is None else tuple(split)

        evaluated_rows = []
        guard_events = []

        if not queries:
            raise ValueError("Evaluation split is empty")

        if len(set(queries)) != len(queries):
            raise ValueError("Evaluation split contains duplicate queries")

        unknown = set(queries) - set(self.runs.queries)
        if unknown:
            raise ValueError(f"Unknown queries: {sorted(unknown)}")

        total_ms = 0.0
        default_total_ms = 0.0
        oracle_total_ms = 0.0
        regressions = 0
        timeouts = 0
        worst_rel_latency = 0.0

        for query in queries:
            decision_record = None

            if hasattr(policy, "decide"):
                decision_record = policy.decide(query)
                choice = decision_record.final
            else:
                choice = policy(query)

            if choice is None:
                hintset = 0
            else:
                if not isinstance(choice, tuple) or len(choice) != 2:
                    raise TypeError(
                        "Policy must return (hintset, dop) or None"
                    )

                hintset, dop = choice

                if int(dop) != self.runs.dop:
                    raise ValueError(
                        "This evaluator currently supports only "
                        "its configured dop"
                    )

            row = self.runs.get(query, int(hintset))
            default = self.runs.default(query)
            default_ms = float(default["exec_ms"])

            timed_out = bool(row["timed_out"])

            if timed_out:
                exec_ms = 2.0 * default_ms
            else:
                if pd.isna(row["exec_ms"]):
                    raise ValueError(
                        f"Missing exec_ms for {query}, "
                        f"hintset={hintset}"
                    )
                exec_ms = float(row["exec_ms"])

            evaluated_rows.append({
                "query": query,
                "proposed": (
                    decision_record.proposed
                    if decision_record is not None
                    else choice
                ),
                "decision": (
                    decision_record.decision.value
                    if (
                        decision_record is not None
                        and decision_record.decision is not None
                    )
                    else None
                ),
                "final": choice,
                "reason": (
                    decision_record.reason
                    if decision_record is not None
                    else "callable"
                ),
                "default_ms": float(default_ms),
                "exec_ms": float(exec_ms),
                "rel_latency": float(exec_ms / default_ms),
                "timed_out": bool(timed_out),
            })

            if decision_record is not None:
                for event in decision_record.events:
                    outcome = self.runs.get(
                        query,
                        event.candidate[0],
                    )
                    guard_events.append({
                        "query": query,
                        "candidate": event.candidate,
                        "decision": event.decision.value,
                        "label": outcome["label"],
                    })
            total_ms += exec_ms
            default_total_ms += default_ms
            oracle_total_ms += self._oracle_ms[query]
            regressions += int(row["label"] == "regression")
            timeouts += int(timed_out)
            worst_rel_latency = max(
                worst_rel_latency,
                exec_ms / default_ms,
            )

        e2e_boost = 1.0 - total_ms / default_total_ms
        oracle_gain = default_total_ms - oracle_total_ms

        boost_of_optimum = (
            (default_total_ms - total_ms) / oracle_gain
            if oracle_gain > 0
            else 0.0
        )

        metrics = {
            "queries": len(queries),
            "workload_ms": total_ms,
            "default_ms": default_total_ms,
            "oracle_ms": oracle_total_ms,
            "e2e_boost": e2e_boost,
            "boost_of_optimum": boost_of_optimum,
            "degradation_rate": regressions / len(queries),
            "timeout_rate": timeouts / len(queries),
            "worst_rel_latency": worst_rel_latency,
            "timeout_runtime_is_lower_bound": timeouts > 0,
        }

        self.records_ = pd.DataFrame(evaluated_rows)
        self.events_ = pd.DataFrame(guard_events)

        metrics.update(performance_metrics(self.records_))

        if not self.events_.empty:
            metrics.update(guard_metrics(self.events_))

        return metrics