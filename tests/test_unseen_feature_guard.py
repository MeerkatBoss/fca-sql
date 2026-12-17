import unittest
import pandas as pd

from fcahbo.guards import UnseenFeatureGuard
from fcahbo.policies import Decision
from fcahbo.gbdt import GbdtSelector

HINT_FEATURES = (
    "off_nestloop",
    "off_mergejoin",
    "off_hashjoin",
    "off_bitmapscan",
    "off_indexonlyscan",
    "off_indexscan",
    "off_seqscan",
)

def make_row(query, hintset, plan_id, same_plan=False):
    row = {
        "query": query,
        "hintset": hintset,
        "candidate": (hintset, 64),
        "is_default": hintset == 0,
        "plan_id": plan_id,
        "same_plan_as_default": same_plan,
        "est_rows": 100.0,
    }
    row.update({feature: False for feature in HINT_FEATURES})
    return row


class FakeWorkload:
    """Minimal workload: frame, row() and plan() are all the guard uses."""

    def __init__(self, frame, catalog):
        self.frame = frame
        self._catalog = catalog
        self._lookup = frame.set_index(["query", "hintset"], drop=False)

    def row(self, query, candidate):
        return self._lookup.loc[(query, candidate[0])]

    def plan(self, query, candidate):
        return self._catalog[(query, self.row(query, candidate)["plan_id"])]


TRAIN_PLAN = {
    "Node Type": "Nested Loop",
    "Plans": [
        {
            "Node Type": "Seq Scan",
            "Relation Name": "title",
        },
        {
            "Node Type": "Index Scan",
            "Relation Name": "movie_info",
        },
    ],
}

UNSEEN_PLAN = {
    "Node Type": "Merge Join",
    "Plans": [
        {
            "Node Type": "Seq Scan",
            "Relation Name": "title",
        },
        {
            "Node Type": "Index Scan",
            "Relation Name": "movie_info",
        },
    ],
}


class UnseenFeatureGuardTest(unittest.TestCase):
    def make_guard(self):
        rows = [
            make_row("train", 1, "train-plan"),
            make_row("test", 1, "known-plan"),
            make_row("test", 2, "unknown-plan"),
            make_row(
                "test",
                0,
                "unknown-default",
                same_plan=True,
            ),
        ]
        catalog = {
            ("train", "train-plan"): TRAIN_PLAN,
            ("test", "known-plan"): TRAIN_PLAN,
            ("test", "unknown-plan"): UNSEEN_PLAN,
            ("test", "unknown-default"): UNSEEN_PLAN,
        }

        workload = FakeWorkload(pd.DataFrame(rows), catalog)
        return UnseenFeatureGuard(workload, ["train"])

    def test_known_plan_is_allowed(self):
        guard = self.make_guard()
        self.assertIs(
            guard.decide("test", (1, 64)),
            Decision.ALLOW,
        )

    def test_unseen_plan_operator_is_vetoed(self):
        guard = self.make_guard()
        self.assertIs(
            guard.decide("test", (2, 64)),
            Decision.VETO,
        )

    def test_default_bypasses_unseen_filter(self):
        guard = self.make_guard()
        self.assertIs(
            guard.decide("test", (0, 64)),
            Decision.ALLOW,
        )


if __name__ == "__main__":
    unittest.main()