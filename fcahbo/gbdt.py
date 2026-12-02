from collections.abc import Iterable

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from fcahbo.io.hbo import HboRuns


Candidate = tuple[int, int]


class GbdtSelector:
    """Rank hint sets by GBDT-predicted effective execution time."""

    HINT_FEATURES = [
        "off_nestloop",
        "off_mergejoin",
        "off_hashjoin",
        "off_bitmapscan",
        "off_indexonlyscan",
        "off_indexscan",
        "off_seqscan",
    ]

    def __init__(
        self,
        runs: HboRuns,
        train_queries: Iterable[str],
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

        train = runs.frame.loc[
            runs.frame["query"].isin(queries)
        ].copy()

        effective_ms = train["exec_ms"].where(
            ~train["timed_out"],
            2.0 * train["default_exec_ms"],
        )

        if effective_ms.isna().any():
            raise ValueError(
                "Missing effective execution time in training data"
            )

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
            self._features(train),
            np.log1p(effective_ms),
        )

    @classmethod
    def _features(cls, frame: pd.DataFrame) -> pd.DataFrame:
        features = frame[cls.HINT_FEATURES].astype(int).copy()

        features["planning_ms_log"] = np.log1p(
            frame["planning_ms"].clip(lower=0)
        )
        features["est_rows_log"] = np.log1p(
            frame["est_rows"].clip(lower=0)
        )
        features["same_plan_as_default"] = frame[
            "same_plan_as_default"
        ].astype(int)

        return features

    def rank(self, query: str) -> list[Candidate]:
        group = self.runs.frame.loc[
            self.runs.frame["query"] == query
        ].sort_values("hintset")

        if group.empty:
            raise KeyError(f"Unknown query: {query!r}")

        predicted = self.model.predict(
            self._features(group)
        )

        order = np.argsort(predicted, kind="stable")

        return [
            (
                int(group.iloc[i]["hintset"]),
                self.runs.dop,
            )
            for i in order
        ]
