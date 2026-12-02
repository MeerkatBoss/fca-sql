import unittest

import pandas as pd

from fcahbo.guards import (
    guard_training_rows,
    is_known_safe,
)


class GuardTrainingRowsTest(unittest.TestCase):
    def test_excludes_default_and_same_plan_rows(self):
        frame = pd.DataFrame({
            "query": ["q", "q", "q", "q"],
            "hintset": [0, 1, 2, 3],
            "same_plan_as_default": [
                True,
                True,
                False,
                False,
            ],
            "label": [0, 0, 1, 0],
        })

        result = guard_training_rows(frame)

        self.assertEqual(
            result["hintset"].tolist(),
            [2, 3],
        )

        self.assertEqual(len(frame), 4)

    def test_default_is_known_safe(self):
        row = pd.Series({
            "hintset": 0,
            "same_plan_as_default": False,
        })

        self.assertTrue(is_known_safe(row))

    def test_same_plan_is_known_safe_but_changed_plan_is_not(self):
        same_plan = pd.Series({
            "hintset": 7,
            "same_plan_as_default": True,
        })
        changed_plan = pd.Series({
            "hintset": 7,
            "same_plan_as_default": False,
        })

        self.assertTrue(is_known_safe(same_plan))
        self.assertFalse(is_known_safe(changed_plan))


if __name__ == "__main__":
    unittest.main()