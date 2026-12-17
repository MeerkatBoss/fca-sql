"""hbo_bench as a Workload.

Candidates are ``(hintset, dop)`` tuples. The default candidate of every query is
``(0, default_dop)``: no operator disabled, at the reference degree of
parallelism. Labels, ``rel_latency`` and ``same_plan_as_default`` in ``frame``
are recomputed against that default, so they differ from the columns stored in
``hbo_runs.parquet`` (which compare with hintset 0 of the *same* dop) whenever
more than one dop is loaded. With a single dop they are identical.

Timeouts: hbo_bench stops a run at about 2x the default runtime of the same dop.
A timed-out run is charged ``timeout_factor x`` that runtime, a lower bound. If
that bound is below the regression threshold relative to the workload default
(possible at dop 1 or 16), the run is labelled ``censored``, not ``regression``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fcahbo.workload import (
    DEFAULT_REGRESSION_THRESHOLD,
    Outcome,
    assign_labels,
    validate_frame,
)


BENCHMARKS = ("JOB", "SQ", "TPCH")
DOPS = (1, 16, 64)
HINTSETS = 128
TIMEOUT_FACTOR = 2.0

HINT_COLUMNS = (
    "off_nestloop",
    "off_mergejoin",
    "off_hashjoin",
    "off_bitmapscan",
    "off_indexonlyscan",
    "off_indexscan",
    "off_seqscan",
)

HboCandidate = tuple[int, int]


def _as_tuple(value: str | int | Iterable, name: str) -> tuple:
    if isinstance(value, (str, int)):
        return (value,)
    value = tuple(value)
    if not value:
        raise ValueError(f"{name} must not be empty")
    return value


class HboWorkload:
    """hbo_bench runs for one or more benchmarks and dops."""

    def __init__(
        self,
        root: str | Path = "datasets/hbo_bench",
        benchmarks: str | Sequence[str] = "JOB",
        dops: int | Sequence[int] = 64,
        default_dop: int | None = None,
        regression_threshold: float = DEFAULT_REGRESSION_THRESHOLD,
        frame: pd.DataFrame | None = None,
    ) -> None:
        benchmarks = _as_tuple(benchmarks, "benchmarks")
        dops = tuple(sorted(set(int(d) for d in _as_tuple(dops, "dops"))))

        unknown = set(benchmarks) - set(BENCHMARKS)
        if unknown:
            raise ValueError(f"Unknown benchmarks: {sorted(unknown)}")
        unknown = set(dops) - set(DOPS)
        if unknown:
            raise ValueError(f"Unknown dops: {sorted(unknown)}")

        if default_dop is None:
            default_dop = 64 if 64 in dops else max(dops)
        if default_dop not in dops:
            raise ValueError("default_dop must be one of the loaded dops")

        self.root = Path(root)
        self.benchmarks = benchmarks
        self.dops = dops
        self.default_dop = int(default_dop)
        self.regression_threshold = float(regression_threshold)
        self.name = f"hbo:{'+'.join(benchmarks)}:dop{'+'.join(map(str, dops))}"

        if frame is None:
            frame = pd.read_parquet(self.root / "hbo_runs.parquet")

        self._frame = self._build(frame)
        validate_frame(self._frame)

        self._queries = tuple(sorted(self._frame["query"].unique()))
        self._position = {
            key: i
            for i, key in enumerate(
                zip(self._frame["query"], self._frame["candidate"])
            )
        }
        self._candidates = {
            query: tuple(group["candidate"])
            for query, group in self._frame.groupby("query", sort=True)
        }
        self._plans: dict | None = None

    # ------------------------------------------------------------------ build

    def _build(self, raw: pd.DataFrame) -> pd.DataFrame:
        selected = raw.loc[
            raw["benchmark"].isin(self.benchmarks) & raw["dop"].isin(self.dops)
        ].copy()

        if selected.empty:
            raise ValueError(
                f"No rows for benchmarks={self.benchmarks}, dops={self.dops}"
            )

        missing = set(self.benchmarks) - set(selected["benchmark"])
        if missing:
            raise ValueError(f"No rows for benchmarks {sorted(missing)}")

        owners = selected.groupby("query")["benchmark"].nunique()
        if owners.gt(1).any():
            raise ValueError(
                "Query names collide across benchmarks: "
                f"{sorted(owners.index[owners.gt(1)])[:5]}"
            )

        key = ["query", "dop", "hintset"]
        if selected.duplicated(key).any():
            raise ValueError("Duplicate (query, dop, hintset) rows")

        per_query = selected.groupby("query").size()
        expected = HINTSETS * len(self.dops)
        if not per_query.eq(expected).all():
            raise ValueError(
                f"Each query must have {expected} runs "
                f"(128 hint sets x {len(self.dops)} dops)"
            )

        selected = selected.sort_values(
            ["benchmark", "query", "dop", "hintset"], kind="stable"
        ).reset_index(drop=True)

        selected["candidate"] = list(
            zip(selected["hintset"].astype(int), selected["dop"].astype(int))
        )
        selected["is_default"] = (selected["hintset"] == 0) & (
            selected["dop"] == self.default_dop
        )

        same_dop_default = selected.loc[
            selected["hintset"] == 0
        ].set_index(["query", "dop"])["exec_ms"]
        selected["dop_default_ms"] = same_dop_default.reindex(
            pd.MultiIndex.from_arrays([selected["query"], selected["dop"]])
        ).to_numpy(dtype=float)

        default = selected.loc[selected["is_default"]].set_index("query")
        selected["default_ms"] = selected["query"].map(default["exec_ms"]).astype(float)
        default_plan = selected["query"].map(default["plan_id"])

        selected["exec_ms"] = selected["exec_ms"].astype(float)
        selected["timed_out"] = selected["timed_out"].astype(bool)
        selected["effective_ms"] = np.where(
            selected["timed_out"],
            TIMEOUT_FACTOR * selected["dop_default_ms"],
            selected["exec_ms"],
        )
        selected["rel_latency"] = selected["effective_ms"] / selected["default_ms"]
        selected["label"] = assign_labels(
            selected["effective_ms"],
            selected["default_ms"],
            selected["timed_out"],
            self.regression_threshold,
        )
        # Identical EXPLAIN JSON at another dop is still a different execution
        # (2,232 such runs in hbo_bench, 272 of them regressions), so the plan
        # only counts as the default's when the dop matches too.
        selected["same_plan_as_default"] = (selected["plan_id"] == default_plan) & (
            selected["dop"] == self.default_dop
        )
        selected["planning_ms"] = selected["planning_ms"].astype(float)

        # The parquet's default_exec_ms is the same-dop default; it is renamed
        # to dop_default_ms above to avoid confusion with default_ms.
        return selected.drop(columns=["default_exec_ms"], errors="ignore")

    # ------------------------------------------------------- Workload protocol

    @property
    def frame(self) -> pd.DataFrame:
        return self._frame

    @property
    def queries(self) -> tuple[str, ...]:
        return self._queries

    def candidates(self, query: str) -> tuple[HboCandidate, ...]:
        try:
            return self._candidates[query]
        except KeyError as exc:
            raise KeyError(f"Unknown query: {query!r}") from exc

    def default_candidate(self, query: str) -> HboCandidate:
        if query not in self._candidates:
            raise KeyError(f"Unknown query: {query!r}")
        return (0, self.default_dop)

    def row(self, query: str, candidate: HboCandidate | None) -> pd.Series:
        if candidate is None:
            candidate = self.default_candidate(query)
        candidate = self._normalize(candidate)
        try:
            position = self._position[(query, candidate)]
        except KeyError as exc:
            raise KeyError(
                f"Unknown query/candidate: {query!r}, {candidate}"
            ) from exc
        return self._frame.iloc[position]

    def outcome(self, query: str, candidate: HboCandidate | None) -> Outcome:
        row = self.row(query, candidate)
        timed_out = bool(row["timed_out"])
        planning = row["planning_ms"]
        return Outcome(
            query=query,
            candidate=row["candidate"],
            is_default=bool(row["is_default"]),
            exec_ms=None if timed_out else float(row["exec_ms"]),
            timed_out=timed_out,
            effective_ms=float(row["effective_ms"]),
            default_ms=float(row["default_ms"]),
            rel_latency=float(row["rel_latency"]),
            label=str(row["label"]),
            planning_ms=None if pd.isna(planning) else float(planning),
            same_plan_as_default=bool(row["same_plan_as_default"]),
        )

    def plan(self, query: str, candidate: HboCandidate) -> dict[str, Any]:
        from fcahbo.io.plans import load_plan_catalog

        if self._plans is None:
            self._plans = load_plan_catalog(self, self.root)
        row = self.row(query, candidate)
        key = (query, row["plan_id"])
        try:
            return self._plans[key]
        except KeyError as exc:
            raise KeyError(f"Missing EXPLAIN plan for {key}") from exc

    # ---------------------------------------------------------------- helpers

    def _normalize(self, candidate) -> HboCandidate:
        if not isinstance(candidate, tuple) or len(candidate) != 2:
            raise TypeError(
                f"hbo candidates are (hintset, dop) tuples, got {candidate!r}"
            )
        hintset, dop = int(candidate[0]), int(candidate[1])
        if not 0 <= hintset < HINTSETS:
            raise ValueError("hintset must be in [0, 127]")
        if dop not in self.dops:
            raise ValueError(f"dop {dop} is not loaded (loaded: {self.dops})")
        return hintset, dop

    def __len__(self) -> int:
        return len(self._frame)

    def __repr__(self) -> str:
        return (
            f"HboWorkload(benchmarks={self.benchmarks}, dops={self.dops}, "
            f"default_dop={self.default_dop}, queries={len(self._queries)})"
        )


class HboRuns(HboWorkload):
    """Single benchmark, single dop: the original adapter, kept for compatibility.

    ``get(query, hintset)`` and ``default(query)`` return frame rows.
    """

    def __init__(
        self,
        root: str | Path = "datasets/hbo_bench",
        benchmark: str = "JOB",
        dop: int = 64,
        regression_threshold: float = DEFAULT_REGRESSION_THRESHOLD,
    ) -> None:
        super().__init__(
            root=root,
            benchmarks=benchmark,
            dops=dop,
            default_dop=dop,
            regression_threshold=regression_threshold,
        )

    @property
    def benchmark(self) -> str:
        return self.benchmarks[0]

    @property
    def dop(self) -> int:
        return self.dops[0]

    def get(self, query: str, hintset: int) -> pd.Series:
        """Return one run; hintset=0 is the default plan."""
        if not 0 <= hintset <= 127:
            raise ValueError("hintset must be in [0, 127]")
        return self.row(query, (hintset, self.dop))

    def default(self, query: str) -> pd.Series:
        return self.get(query, 0)
