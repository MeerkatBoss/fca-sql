from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from fcahbo.io.plans import load_default_signatures
from fcahbo.policies import Candidate, CandidateContext
from fcahbo.workload import check_queries


PlanSignature = tuple


class HeroLikeSelector:
    """Reuse best train candidates for the same logical default plan.

    Simplified HERO-like baseline: for each training query take its fastest
    finished candidate; a test query gets the candidates of training queries
    with the same default-plan signature, best relative latency first, and
    nothing (= default plan) otherwise. The score is the training relative
    latency of the candidate.
    """

    SCORE_KIND = "train_rel_latency"

    def __init__(
        self,
        workload,
        train_queries: Iterable[str],
        plan_root: str | Path | None = None,
    ) -> None:
        queries = check_queries(workload, train_queries, "Training")

        if plan_root is None:
            plan_root = getattr(workload, "root", "datasets/hbo_bench")

        self.workload = workload
        self.train_queries = frozenset(queries)
        self._signatures = load_default_signatures(workload, plan_root)

        frame = workload.frame
        observed: dict[PlanSignature, list[tuple[float, int, str, Candidate]]] = (
            defaultdict(list)
        )

        for query in queries:
            group = frame.loc[frame["query"] == query]
            finished = group.loc[~group["timed_out"]]

            # Frame order breaks ties: the first candidate wins.
            best_position = int(np.argmin(finished["effective_ms"].to_numpy()))
            best = finished.iloc[best_position]
            order = workload.candidates(query).index(best["candidate"])

            observed[self._signatures[query]].append(
                (
                    float(best["effective_ms"]) / float(best["default_ms"]),
                    order,
                    query,
                    best["candidate"],
                )
            )

        self._ranked_by_default_plan: dict[
            PlanSignature, list[tuple[Candidate, float]]
        ] = {}

        for signature, rows in observed.items():
            ranked: list[tuple[Candidate, float]] = []
            seen: set = set()

            for rel_latency, _order, _query, candidate in sorted(
                rows, key=lambda r: r[:3]
            ):
                if candidate not in seen:
                    ranked.append((candidate, rel_latency))
                    seen.add(candidate)

            self._ranked_by_default_plan[signature] = ranked

    def rank_with_context(self, query: str) -> list[tuple[Candidate, CandidateContext]]:
        signature = self._signatures[query]
        return [
            (
                candidate,
                CandidateContext(
                    rank=rank, score=rel_latency, score_kind=self.SCORE_KIND
                ),
            )
            for rank, (candidate, rel_latency) in enumerate(
                self._ranked_by_default_plan.get(signature, [])
            )
        ]

    def rank(self, query: str) -> list[Candidate]:
        return [candidate for candidate, _ in self.rank_with_context(query)]
