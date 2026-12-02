from collections.abc import Iterable

from fcahbo.eval.offline import Policy
from fcahbo.io.hbo import HboRuns


def best_global_hint_policy(
    runs: HboRuns,
    train_queries: Iterable[str],
) -> Policy:
    """Choose one hint set by total effective runtime on train only."""
    queries = tuple(train_queries)

    if not queries:
        raise ValueError("Training query list is empty")

    if len(set(queries)) != len(queries):
        raise ValueError("Training query list contains duplicates")

    unknown = set(queries) - set(runs.queries)
    if unknown:
        raise ValueError(
            f"Unknown training queries: {sorted(unknown)}"
        )

    train = runs.frame.loc[
        runs.frame["query"].isin(queries)
    ].copy()

    # Use the same timeout convention as OfflineEvaluator.
    train["effective_exec_ms"] = train["exec_ms"].where(
        ~train["timed_out"],
        2.0 * train["default_exec_ms"],
    )

    if train["effective_exec_ms"].isna().any():
        raise ValueError(
            "Missing effective execution time in training data"
        )

    scores = (
        train.groupby("hintset")["effective_exec_ms"]
        .sum()
        .sort_index()
    )

    # sort_index makes tie-breaking deterministic:
    # the lowest hintset wins.
    best_hintset = int(scores.idxmin())

    def policy(_query: str) -> tuple[int, int]:
        return best_hintset, runs.dop

    return policy
