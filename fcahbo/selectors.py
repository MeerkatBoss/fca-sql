from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from fcahbo.io.hbo import HboRuns
from fcahbo.io.plans import load_default_signatures


Candidate = tuple[int, int]
PlanSignature = tuple


class HeroLikeSelector:
    """Reuse best train hints for the same logical default plan.

    Simplified HERO-like baseline.
    """

    def __init__(
        self,
        runs: HboRuns,
        train_queries: Iterable[str],
        plan_root: str | Path = "datasets/hbo_bench",
    ) -> None:
        queries = tuple(train_queries)

        if not queries:
            raise ValueError("Training query list is empty")

        if len(set(queries)) != len(queries):
            raise ValueError(
                "Training query list contains duplicates"
            )

        unknown = set(queries) - set(runs.queries)

        if unknown:
            raise ValueError(
                f"Unknown training queries: {sorted(unknown)}"
            )

        self.runs = runs
        self.train_queries = frozenset(queries)
        self._signatures = load_default_signatures(
            runs,
            plan_root,
        )

        self._ranked_by_default_plan: dict[
            PlanSignature,
            list[Candidate],
        ] = {}

        observed: dict[
            PlanSignature,
            list[tuple[float, int, str]],
        ] = defaultdict(list)

        for query in queries:
            default = runs.default(query)
            default_ms = float(default["exec_ms"])

            group = runs.frame.loc[
                runs.frame["query"] == query
            ]

            finished = group.loc[
                ~group["timed_out"] & group["exec_ms"].notna()
            ]

            best = finished.sort_values(
                ["exec_ms", "hintset"],
                kind="stable",
            ).iloc[0]

            observed[self._signatures[query]].append(
                (
                    float(best["exec_ms"]) / default_ms,
                    int(best["hintset"]),
                    query,
                )
            )

        for signature, rows in observed.items():
            ranked: list[Candidate] = []
            seen: set[Candidate] = set()

            for _rel_latency, hintset, _query in sorted(rows):
                candidate = (hintset, runs.dop)

                if candidate not in seen:
                    ranked.append(candidate)
                    seen.add(candidate)

            self._ranked_by_default_plan[signature] = ranked

    def rank(self, query: str) -> list[Candidate]:
        signature = self._signatures[query]

        return list(
            self._ranked_by_default_plan.get(signature, [])
        )
