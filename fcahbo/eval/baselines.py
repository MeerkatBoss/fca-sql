from collections.abc import Iterable

from fcahbo.eval.offline import Policy
from fcahbo.workload import Workload, check_queries


def best_global_hint_policy(
    workload: Workload,
    train_queries: Iterable[str],
) -> Policy:
    """Choose one candidate by total effective runtime on train only.

    Requires every training query to have the same candidate set (true for
    hbo_bench hint sets). Ties go to the candidate listed first.
    """
    queries = check_queries(workload, train_queries, "Training")

    order = workload.candidates(queries[0])
    for query in queries[1:]:
        if set(workload.candidates(query)) != set(order):
            raise ValueError(
                "best_global needs the same candidate set for every query"
            )

    train = workload.frame.loc[workload.frame["query"].isin(queries)]

    # Timeouts enter at their lower bound, as in OfflineEvaluator.
    position = {candidate: i for i, candidate in enumerate(order)}
    scores = (
        train["effective_ms"]
        .groupby(train["candidate"].map(position))
        .sum()
        .reindex(range(len(order)))
    )

    if scores.isna().any():
        raise ValueError("Missing effective execution time in training data")

    best = order[int(scores.to_numpy().argmin())]

    def policy(_query: str):
        return best

    return policy
