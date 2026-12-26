"""Observed frame-level counts for the separate descriptive comparison."""

import csv
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import posthoc04

HERE = Path(__file__).resolve().parent


class FrameCounts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with (HERE / "data/units.csv").open(newline="") as src:
            cls.rows = list(csv.DictReader(src))

    def test_patterns(self):
        counts = posthoc04.summarize(self.rows)
        self.assertEqual(counts, posthoc04.summarize(reversed(self.rows)))
        for family, total in (("byte", (18, 17)), ("word", (12, 9))):
            self.assertEqual(
                tuple(
                    sum(counts[family, i][j] == 16 for i in range(22)) for j in (0, 1)
                ),
                total,
            )
        self.assertEqual(counts["byte", 3], (8, 6))
        self.assertEqual(counts["word", 2], (7, 4))

    def test_missing_or_duplicated_exchange(self):
        idx = next(
            i
            for i, row in enumerate(self.rows)
            if row["mode"] == "h7" and row["d"] == row["q"] == "1"
        )
        with self.assertRaises(KeyError):
            posthoc04.summarize(self.rows[:idx] + self.rows[idx + 1 :])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            posthoc04.summarize(self.rows + [self.rows[idx]])


if __name__ == "__main__":
    unittest.main()
