import unittest

from fcahbo.features.plan_tokens import plan_tokens


class PlanTokensTest(unittest.TestCase):
    def setUp(self):
        self.plan = {
            "Node Type": "Nested Loop",
            "Join Type": "Inner",
            "Plans": [
                {
                    "Node Type": "Seq Scan",
                    "Relation Name": "title",
                    "Filter": "production_year > 2000",
                },
                {
                    "Node Type": "Index Scan",
                    "Relation Name": "movie_info",
                    "Index Cond": "movie_id = title.id",
                },
            ],
        }

    def test_extracts_operators_relations_and_tree_edges(self):
        tokens = plan_tokens(self.plan)

        self.assertIn("plan:root=Nested Loop", tokens)
        self.assertIn("plan:op=Seq Scan", tokens)
        self.assertIn("plan:op=Index Scan", tokens)
        self.assertIn(
            "plan:join=Nested Loop:Inner",
            tokens,
        )
        self.assertIn("plan:scan=Seq Scan@title", tokens)
        self.assertIn(
            "plan:scan=Index Scan@movie_info",
            tokens,
        )
        self.assertIn(
            "plan:edge=Nested Loop>Seq Scan",
            tokens,
        )
        self.assertIn(
            "plan:scan_edge=Nested Loop>Index Scan@movie_info",
            tokens,
        )

    def test_extracts_shape_and_condition_presence(self):
        tokens = plan_tokens(self.plan)

        self.assertIn("plan:depth>=2", tokens)
        self.assertNotIn("plan:depth>=4", tokens)

        self.assertIn("plan:nodes>=2", tokens)
        self.assertNotIn("plan:nodes>=4", tokens)

        self.assertIn("plan:has=Filter", tokens)
        self.assertIn("plan:has=Index Cond", tokens)

    def test_does_not_export_condition_text_or_execution_fields(self):
        plan = {
            **self.plan,
            "Actual Rows": 123456,
            "Total Runtime": 999.0,
        }

        tokens = plan_tokens(plan)
        joined = "\n".join(sorted(tokens))

        self.assertNotIn("production_year", joined)
        self.assertNotIn("2000", joined)
        self.assertNotIn("movie_id = title.id", joined)
        self.assertNotIn("123456", joined)
        self.assertNotIn("999", joined)


if __name__ == "__main__":
    unittest.main()