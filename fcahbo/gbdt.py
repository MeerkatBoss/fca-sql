from collections.abc import Iterable

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from fcahbo.features.tabular import HINT_FEATURES, hint_plan_features, uses_dop
from fcahbo.policies import Candidate, CandidateContext
from fcahbo.workload import Workload, check_queries


class GbdtSelector:
    """Rank candidates by GBDT-predicted log effective execution time.

    Features are hint bits, planning time, root row estimate and the
    same-plan flag (plus dop when several dops are loaded); no query features.
    Timed-out training runs enter at their timeout lower bound.
    """

    HINT_FEATURES = list(HINT_FEATURES)
    SCORE_KIND = "predicted_log1p_ms"

    def __init__(
        self,
        workload: Workload,
        train_queries: Iterable[str],
    ) -> None:
        queries = check_queries(workload, train_queries, "Training")

        self.workload = workload
        self.train_queries = frozenset(queries)
        self.include_dop = uses_dop(workload.frame)

        train = workload.frame.loc[workload.frame["query"].isin(queries)]

        self.model = LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=20,
            random_state=42,
            n_jobs=1,
            verbosity=-1,
            deterministic=True,
            force_col_wise=True,
        )

        self.model.fit(
            hint_plan_features(train, self.include_dop),
            np.log1p(train["effective_ms"]),
        )

        self._cache: dict[str, list[tuple[Candidate, CandidateContext]]] = {}

    # Kept for code that calls GbdtSelector._features(frame) on one-dop data.
    @staticmethod
    def _features(frame: pd.DataFrame) -> pd.DataFrame:
        return hint_plan_features(frame, include_dop=False)

    def rank_with_context(self, query: str) -> list[tuple[Candidate, CandidateContext]]:
        if query not in self._cache:
            group = self.workload.frame.loc[self.workload.frame["query"] == query]

            if group.empty:
                raise KeyError(f"Unknown query: {query!r}")

            predicted = self.model.predict(
                hint_plan_features(group, self.include_dop)
            )
            order = np.argsort(predicted, kind="stable")
            candidates = group["candidate"].to_numpy()

            self._cache[query] = [
                (
                    candidates[i],
                    CandidateContext(
                        rank=rank,
                        score=float(predicted[i]),
                        score_kind=self.SCORE_KIND,
                    ),
                )
                for rank, i in enumerate(order)
            ]

        return list(self._cache[query])

    def rank(self, query: str) -> list[Candidate]:
        return [candidate for candidate, _ in self.rank_with_context(query)]
