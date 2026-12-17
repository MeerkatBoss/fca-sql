"""Dataset-independent interface between data, selectors, guard rails and evaluation.

A *workload* is a set of queries, each with a finite set of *candidates*
(ways to run it) and one *default* candidate. Every (query, candidate) pair
has a recorded outcome that can be looked up offline.

| Dataset   | Candidate                  | Default                    |
| --------- | -------------------------- | -------------------------- |
| hbo_bench | (hintset, dop)             | (0, default_dop)           |
| Eraser    | Lero candidate index       | candidate 0 (PostgreSQL)   |
| SPQD      | RCE candidate plan id      | plan PostgreSQL picks      |

Candidates are opaque and hashable: only the workload interprets them.
Selectors return ranked candidates, guard rails judge one candidate, and a
policy returns a candidate or ``None`` (= run the default).

Every workload exposes a ``frame`` with one row per (query, candidate) and at
least the columns in ``REQUIRED_COLUMNS``; dataset-specific feature columns
(hint bits, dop, plan ids, estimates) may be added. Labels are always relative
to the workload's default candidate of the same query.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd


Candidate = Hashable

REGRESSION = "regression"
IMPROVEMENT = "improvement"
SAFE = "safe"
# Timed out, but the timeout bound is below the regression threshold relative to
# the workload default, so whether it regresses is unknown.
CENSORED = "censored"

LABELS = (IMPROVEMENT, SAFE, REGRESSION, CENSORED)

DEFAULT_REGRESSION_THRESHOLD = 1.2

REQUIRED_COLUMNS = (
    "query",
    "candidate",
    "is_default",
    "exec_ms",          # measured runtime; NaN when timed out
    "timed_out",
    "effective_ms",     # exec_ms, or the timeout lower bound when timed out
    "default_ms",       # runtime of this query's default candidate
    "rel_latency",      # effective_ms / default_ms (lower bound when timed out)
    "label",            # one of LABELS
    "planning_ms",      # NaN when the dataset does not record it
    "same_plan_as_default",
)


class Unsupported(ValueError):
    """A method cannot run on this workload or with this selector.

    Runners skip the combination (and say so) instead of failing; any other
    error is a real failure.
    """


@dataclass(frozen=True)
class Outcome:
    """Recorded result of running one candidate for one query."""

    query: str
    candidate: Candidate
    is_default: bool
    exec_ms: float | None
    timed_out: bool
    effective_ms: float
    default_ms: float
    rel_latency: float
    label: str
    planning_ms: float | None
    same_plan_as_default: bool

    @property
    def is_lower_bound(self) -> bool:
        """True when effective_ms is only a lower bound on the real runtime."""
        return self.timed_out


@runtime_checkable
class Workload(Protocol):
    """Offline lookup table of candidate outcomes."""

    name: str
    regression_threshold: float

    @property
    def frame(self) -> pd.DataFrame:
        ...

    @property
    def queries(self) -> tuple[str, ...]:
        ...

    def candidates(self, query: str) -> tuple[Candidate, ...]:
        """All candidates of the query, default included, in a fixed order."""
        ...

    def default_candidate(self, query: str) -> Candidate:
        ...

    def row(self, query: str, candidate: Candidate | None) -> pd.Series:
        """The candidate's row of ``frame`` (features + outcome); None = default."""
        ...

    def outcome(self, query: str, candidate: Candidate | None) -> Outcome:
        """Outcome of a candidate; ``None`` means the default candidate."""
        ...

    def plan(self, query: str, candidate: Candidate) -> dict[str, Any] | None:
        """EXPLAIN plan (root node dict) at planning time, if the dataset has one."""
        ...


def assign_labels(
    effective_ms: pd.Series,
    default_ms: pd.Series,
    timed_out: pd.Series,
    threshold: float = DEFAULT_REGRESSION_THRESHOLD,
) -> pd.Series:
    """Label runs relative to the default with a symmetric threshold.

    regression:  rel >= threshold, or timed out with a bound already >= threshold
    improvement: rel <= 1 / threshold (finished runs only)
    censored:    timed out with a bound below the threshold
    safe:        otherwise
    """
    if threshold <= 1.0:
        raise ValueError("regression threshold must be > 1")

    rel = effective_ms / default_ms
    timed_out = timed_out.astype(bool)

    labels = pd.Series(SAFE, index=effective_ms.index, dtype=object)
    labels[(~timed_out) & (rel <= 1.0 / threshold)] = IMPROVEMENT
    labels[rel >= threshold] = REGRESSION
    labels[timed_out & (rel < threshold)] = CENSORED

    return labels


def validate_frame(frame: pd.DataFrame) -> None:
    """Check the columns and invariants every workload frame must satisfy."""
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Workload frame misses columns: {sorted(missing)}")

    if frame.duplicated(["query", "candidate"]).any():
        raise ValueError("Duplicate (query, candidate) rows")

    defaults = frame.loc[frame["is_default"]].groupby("query").size()
    queries = frame["query"].unique()
    if len(defaults) != len(queries) or not defaults.eq(1).all():
        raise ValueError("Each query needs exactly one default candidate")

    if frame.loc[frame["is_default"], "timed_out"].any():
        raise ValueError("Default candidates must have finished")

    bad = ~frame["label"].isin(LABELS)
    if bad.any():
        raise ValueError(f"Unknown labels: {sorted(frame.loc[bad, 'label'].unique())}")

    finished = ~frame["timed_out"].astype(bool)
    if frame.loc[finished, "exec_ms"].isna().any():
        raise ValueError("Finished runs must have exec_ms")

    if not np.isfinite(frame["effective_ms"]).all():
        raise ValueError("effective_ms must be finite")


def check_queries(workload: Workload, queries: Iterable[str], what: str) -> tuple[str, ...]:
    """Validate a query list: non-empty, no duplicates, all known."""
    queries = tuple(queries)

    if not queries:
        raise ValueError(f"{what} query list is empty")

    if len(set(queries)) != len(queries):
        raise ValueError(f"{what} query list contains duplicates")

    unknown = set(queries) - set(workload.queries)
    if unknown:
        raise ValueError(f"Unknown {what.lower()} queries: {sorted(unknown)}")

    return queries
