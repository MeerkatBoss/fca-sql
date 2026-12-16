from collections.abc import Iterable

import pandas as pd
from lightgbm import LGBMClassifier

from fcahbo.features.plan_tokens import plan_tokens
from fcahbo.features.tabular import HINT_FEATURES, hint_plan_features, uses_dop
from fcahbo.policies import Candidate, CandidateContext, Decision
from fcahbo.workload import CENSORED, REGRESSION, check_queries


class GbdtRegressionGuard:
    """Veto candidates with predicted regression probability >= threshold.

    Trained on changed-plan, non-default candidates of the training queries;
    censored runs (regression unknown) are left out.
    """

    def __init__(
        self,
        workload,
        train_queries: Iterable[str],
        threshold: float = 0.5,
    ) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be in [0, 1]")

        self.workload = workload
        self.train_queries = frozenset(
            check_queries(workload, train_queries, "Training")
        )
        self.threshold = threshold
        self.include_dop = uses_dop(workload.frame)

        self._cache: dict[str, dict[Candidate, float]] = {}

        train = workload.frame.loc[
            workload.frame["query"].isin(self.train_queries)
        ]
        train = guard_training_rows(train)
        train = train.loc[train["label"] != CENSORED]

        target = (train["label"] == REGRESSION).astype(int)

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

        self.model.fit(hint_plan_features(train, self.include_dop), target)

    def probability(self, query: str, candidate: Candidate) -> float:
        if query not in self._cache:
            group = self.workload.frame.loc[self.workload.frame["query"] == query]

            if group.empty:
                raise KeyError(f"Unknown query: {query!r}")

            probabilities = self.model.predict_proba(
                hint_plan_features(group, self.include_dop)
            )[:, 1]

            self._cache[query] = dict(
                zip(group["candidate"], map(float, probabilities))
            )

        return self._cache[query][candidate]

    def decide(
        self,
        query: str,
        candidate: Candidate,
        context: CandidateContext | None = None,
    ) -> Decision:
        if is_known_safe(self.workload.row(query, candidate)):
            return Decision.ALLOW

        if self.probability(query, candidate) >= self.threshold:
            return Decision.VETO

        return Decision.ALLOW


class UnseenFeatureGuard:
    """Veto a candidate if any of its planning-time tokens never occurred in training.

    A blunt simplification of Eraser stage 1, which instead measures model
    accuracy inside unseen-feature subspaces. Not Eraser itself.
    """

    EST_ROWS_THRESHOLDS = (1e2, 1e3, 1e4, 1e5, 1e6, 1e7)

    def __init__(self, workload, train_queries: Iterable[str]) -> None:
        self.workload = workload
        self.include_dop = uses_dop(workload.frame)

        train_queries = set(train_queries)
        train_frame = workload.frame.loc[
            workload.frame["query"].isin(train_queries)
        ]
        train_frame = guard_training_rows(train_frame)

        self.seen_tokens_: set[str] = set()

        for _, row in train_frame.iterrows():
            self.seen_tokens_.update(self._tokens(row))

    def _tokens(self, row: pd.Series) -> frozenset[str]:
        tokens = set()

        for feature in HINT_FEATURES:
            if bool(row[feature]):
                tokens.add(f"hint:{feature}")

        if self.include_dop:
            tokens.add(f"hint:dop={int(row['dop'])}")

        est_rows = float(row["est_rows"])
        for threshold in self.EST_ROWS_THRESHOLDS:
            if est_rows >= threshold:
                tokens.add(f"hint:est_rows>={threshold:g}")

        tokens.update(plan_tokens(self.workload.plan(row["query"], row["candidate"])))
        return frozenset(tokens)

    def decide(
        self,
        query: str,
        candidate: Candidate,
        context: CandidateContext | None = None,
    ) -> Decision:
        row = self.workload.row(query, candidate)

        if is_known_safe(row):
            return Decision.ALLOW

        if self._tokens(row) - self.seen_tokens_:
            return Decision.VETO

        return Decision.ALLOW


def _default_mask(frame: pd.DataFrame) -> pd.Series:
    if "is_default" in frame.columns:
        return frame["is_default"].astype(bool)
    return frame["hintset"] == 0


def guard_training_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows a guard can learn from: not the default, and a plan that differs from it."""
    if "is_default" not in frame.columns and "hintset" not in frame.columns:
        raise KeyError("Missing guard-training columns: ['is_default' or 'hintset']")
    if "same_plan_as_default" not in frame.columns:
        raise KeyError("Missing guard-training columns: ['same_plan_as_default']")

    same_plan = frame["same_plan_as_default"].fillna(False).astype(bool)

    return frame.loc[~_default_mask(frame) & ~same_plan].copy()


def is_known_safe(row: pd.Series) -> bool:
    """The default, or any candidate with the default's plan, cannot regress."""
    if "is_default" in row.index:
        if bool(row["is_default"]):
            return True
    elif int(row["hintset"]) == 0:
        return True

    same_plan = row["same_plan_as_default"]
    if pd.isna(same_plan):
        return False

    return bool(same_plan)
