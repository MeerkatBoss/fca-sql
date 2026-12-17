"""Offline evaluation of policies by latency lookup on any Workload."""

from collections.abc import Callable, Hashable, Iterable
from typing import TypeAlias

import numpy as np
import pandas as pd

from fcahbo.workload import CENSORED, REGRESSION, Workload, check_queries
from .metrics import guard_metrics, performance_metrics


Policy: TypeAlias = Callable[[str], Hashable | None]


def default_policy(_query: str) -> None:
    """None means run the default plan, as specified in proposal.md."""
    return None


class OfflineEvaluator:
    """Replay a policy's choices against recorded outcomes.

    Cost of a query = execution time of the chosen candidate, plus its planning
    time when ``include_planning`` is set. Timed-out runs are charged their
    timeout lower bound (see the workload), so totals that include them are
    lower bounds and are flagged.

    After ``evaluate`` the per-query table is in ``records_`` and the guard
    decisions in ``events_``. In ``records_``, ``exec_ms`` and ``default_ms`` are
    the costs used by the metrics (with planning if enabled); the parts are in
    ``run_ms``, ``planning_ms``, ``default_run_ms`` and ``default_planning_ms``.
    """

    def __init__(
        self,
        workload: Workload,
        include_planning: bool = False,
    ) -> None:
        self.workload = workload
        self.include_planning = include_planning
        self._oracle_choices: dict[str, Hashable] = {}
        self._oracle_ms: dict[str, float] = {}

        frame = workload.frame
        cost = self._cost(frame["effective_ms"], frame["planning_ms"])

        # Frame order defines tie-breaking: the first candidate wins.
        finished = frame.assign(_cost=cost).loc[~frame["timed_out"]]

        for query, group in finished.groupby("query", sort=True):
            best = group.iloc[int(np.argmin(group["_cost"].to_numpy()))]
            self._oracle_choices[query] = best["candidate"]
            self._oracle_ms[query] = float(best["_cost"])

        missing = set(workload.queries) - set(self._oracle_choices)
        if missing:
            raise ValueError(f"No finished run for {sorted(missing)}")

    # ------------------------------------------------------------------ costs

    def _cost(self, run_ms, planning_ms):
        if not self.include_planning:
            return run_ms

        if isinstance(planning_ms, pd.Series):
            missing = planning_ms.isna().any()
        else:
            missing = planning_ms is None or pd.isna(planning_ms)

        if missing:
            raise ValueError(
                "include_planning=True but the workload has no planning time"
            )
        return run_ms + planning_ms

    # ---------------------------------------------------------------- oracle

    def oracle_policy(self) -> Policy:
        """Return the best finished candidate for each evaluation query."""
        choices = self._oracle_choices.copy()
        return lambda query: choices[query]

    # -------------------------------------------------------------- evaluate

    def evaluate(
        self,
        policy: Policy,
        split: Iterable[str] | None = None,
    ) -> dict[str, float | int | bool]:
        queries = (
            self.workload.queries
            if split is None
            else check_queries(self.workload, split, "Evaluation")
        )

        rows = []
        guard_events = []

        for query in queries:
            decision_record = None

            if hasattr(policy, "decide"):
                decision_record = policy.decide(query)
                choice = decision_record.final
            else:
                choice = policy(query)

            outcome = self.workload.outcome(query, choice)
            default = self.workload.outcome(query, None)

            run_ms = outcome.effective_ms
            planning_ms = outcome.planning_ms
            default_run_ms = default.effective_ms
            default_planning_ms = default.planning_ms

            cost = self._cost(run_ms, planning_ms)
            default_cost = self._cost(default_run_ms, default_planning_ms)

            rows.append({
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
                "candidate": outcome.candidate,
                "final_rank": (
                    decision_record.final_rank
                    if decision_record is not None
                    else None
                ),
                "reason": (
                    decision_record.reason
                    if decision_record is not None
                    else "callable"
                ),
                "default_ms": float(default_cost),
                "exec_ms": float(cost),
                "rel_latency": float(cost / default_cost),
                "run_ms": float(run_ms),
                "planning_ms": planning_ms,
                "default_run_ms": float(default_run_ms),
                "default_planning_ms": default_planning_ms,
                "oracle_ms": self._oracle_ms[query],
                "label": outcome.label,
                "timed_out": outcome.timed_out,
            })

            if decision_record is not None:
                for event in decision_record.events:
                    event_outcome = self.workload.outcome(query, event.candidate)
                    context = event.context
                    guard_events.append({
                        "query": query,
                        "candidate": event.candidate,
                        "rank": None if context is None else context.rank,
                        "score": None if context is None else context.score,
                        "decision": event.decision.value,
                        "label": event_outcome.label,
                    })

        records = pd.DataFrame(rows)
        events = pd.DataFrame(guard_events)

        total_ms = float(records["exec_ms"].sum())
        default_total_ms = float(records["default_ms"].sum())
        oracle_total_ms = float(records["oracle_ms"].sum())
        oracle_gain = default_total_ms - oracle_total_ms

        timeouts = int(records["timed_out"].sum())

        metrics = {
            "queries": len(queries),
            "workload_ms": total_ms,
            "default_ms": default_total_ms,
            "oracle_ms": oracle_total_ms,
            "e2e_boost": 1.0 - total_ms / default_total_ms,
            "boost_of_optimum": (
                (default_total_ms - total_ms) / oracle_gain
                if oracle_gain > 0
                else 0.0
            ),
            "label_regression_rate": float(
                (records["label"] == REGRESSION).mean()
            ),
            "censored_rate": float((records["label"] == CENSORED).mean()),
            "timeout_rate": timeouts / len(queries),
            "timeout_runtime_is_lower_bound": timeouts > 0,
            "planning_included": self.include_planning,
        }

        # Adds R, B, gm_speedup, tails, worst_rel_latency and degradation_rate
        # (share of queries with cost >= 1.2x default).
        metrics.update(performance_metrics(records))

        if not events.empty:
            metrics.update(guard_metrics(events))

        self.records_ = records
        self.events_ = events

        return metrics
