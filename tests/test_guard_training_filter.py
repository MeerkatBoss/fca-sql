import unittest

import pandas as pd

from fcahbo.guards import guard_training_rows


class GuardTrainingRowsTest(unittest.TestCase):
    def test_drops_default_and_same_plan_rows(self) -> None:
        frame = pd.DataFrame({
            "hintset": [0, 1, 2, 3],
            "same_plan_as_default": [True, True, False, False],
            "label": ["safe", "safe", "regression", "improvement"],
        })
        out = guard_training_rows(frame)
        self.assertEqual(list(out["hintset"]), [2, 3])
        self.assertEqual(len(frame), 4)

    def test_keeps_columns(self) -> None:
        frame = pd.DataFrame({"hintset": [0, 5], "same_plan_as_default": [True, False]})
        self.assertEqual(list(guard_training_rows(frame).columns), list(frame.columns))


if __name__ == "__main__":
    unittest.main()