from collections.abc import Iterable

from lightgbm import LGBMClassifier

from fcahbo.gbdt import GbdtSelector
from fcahbo.io.hbo import HboRuns
from fcahbo.policies import Decision
from fcahbo.features.plan_tokens import plan_tokens
from fcahbo.io.plans import load_plan_catalog

import pandas as pd

HINT_FEATURES = (
    "off_nestloop",
    "off_mergejoin",
    "off_hashjoin",
    "off_bitmapscan",
    "off_indexonlyscan",
    "off_indexscan",
    "off_seqscan",
)

Candidate = tuple[int, int]

def _validate_train_queries(
    runs: HboRuns,
    train_queries: Iterable[str],
) -> frozenset[str]:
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

    return frozenset(queries)


class GbdtRegressionGuard:
    """Veto candidates with predicted regression probability >= threshold."""

    def __init__(
        self,
        runs: HboRuns,
        train_queries: Iterable[str],
        threshold: float = 0.5,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")

        self.runs = runs
        self.train_queries = _validate_train_queries(
            runs,
            train_queries,
        )
        self.threshold = threshold

        self._cache: dict[str, dict[int, float]] = {}

        train = runs.frame.loc[
            runs.frame["query"].isin(self.train_queries)
        ]

        train = guard_training_rows(train)

        target = (
            train["label"] == "regression"
        ).astype(int)

        self.model = LGBMClassifier(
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
            GbdtSelector._features(train),
            target,
        )

    def _probabilities(
        self,
        query: str,
    ) -> dict[int, float]:
        if query not in self._cache:
            group = self.runs.frame.loc[
                self.runs.frame["query"] == query
            ]

            if group.empty:
                raise KeyError(f"Unknown query: {query!r}")

            probabilities = self.model.predict_proba(
                GbdtSelector._features(group)
            )[:, 1]

            self._cache[query] = {
                int(hintset): float(probability)
                for hintset, probability in zip(
                    group["hintset"],
                    probabilities,
                )
            }

        return self._cache[query]

    def decide(
        self,
        query: str,
        candidate: Candidate,
    ) -> Decision:
        hintset, dop = candidate

        if dop != self.runs.dop:
            raise ValueError(
                "Candidate dop does not match the adapter"
            )

        if is_known_safe(self.runs.get(query, hintset)):
            return Decision.ALLOW

        probability = self._probabilities(query)[hintset]

        if probability >= self.threshold:
            return Decision.VETO

        return Decision.ALLOW

class UnseenFeatureGuard:
    EST_ROWS_THRESHOLDS = (1e2, 1e3, 1e4, 1e5, 1e6, 1e7)

    def __init__(self, runs, train_queries):
        self.runs = runs
        self._plans = load_plan_catalog(runs)

        train_queries = set(train_queries)
        train_frame = runs.frame.loc[
            runs.frame["query"].isin(train_queries)
        ]
        train_frame = guard_training_rows(train_frame)

        self.seen_tokens_ = set()

        for _, row in train_frame.iterrows():
            self.seen_tokens_.update(self._tokens(row))

    def _tokens(self, row) -> frozenset[str]:
        tokens = set()

        for feature in HINT_FEATURES:
            if bool(row[feature]):
                tokens.add(f"hint:{feature}")

        est_rows = float(row["est_rows"])
        for threshold in self.EST_ROWS_THRESHOLDS:
            if est_rows >= threshold:
                tokens.add(f"hint:est_rows>={threshold:g}")

        key = (row["query"], row["plan_id"])
        try:
            plan = self._plans[key]
        except KeyError as error:
            raise KeyError(
                f"Missing EXPLAIN plan for {key}"
            ) from error

        tokens.update(plan_tokens(plan))
        return frozenset(tokens)

    def decide(self, query, candidate) -> Decision:
        hintset, _ = candidate
        row = self.runs.get(query, hintset)

        if is_known_safe(row):
            return Decision.ALLOW

        unseen = self._tokens(row) - self.seen_tokens_
        if unseen:
            return Decision.VETO

        return Decision.ALLOW

def guard_training_rows(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"hintset", "same_plan_as_default"}
    missing = required - set(frame.columns)
    if missing:
        raise KeyError(
            f"Missing guard-training columns: {sorted(missing)}"
        )

    same_plan = (
        frame["same_plan_as_default"]
        .fillna(False)
        .astype(bool)
    )

    return frame.loc[
        (frame["hintset"] != 0) & ~same_plan
    ].copy()


def is_known_safe(row: pd.Series) -> bool:
    if int(row["hintset"]) == 0:
        return True

    same_plan = row["same_plan_as_default"]
    if pd.isna(same_plan):
        return False

    return bool(same_plan)