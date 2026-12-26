import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import resolution06 as res
from test_score06 import fixture
from read06 import Read


class Levels(unittest.TestCase):
    def test_round_before_subtract(self):
        z = Read(0.006, 5, 0.3, 0.01, 0.01)
        self.assertEqual(res.level(z, [4, 5]), (0.006, 0.006, 0.01, 0, 1, -1))
        self.assertEqual(res.level(z, [6, 7])[-1], 0)

    def test_columns(self):
        signs = res.sc.CELLS
        self.assertEqual(
            [signs[j] for j in res.BUDGETS["reverse_m"]], [(1, 1), (-1, 1)]
        )
        self.assertEqual(
            [signs[j] for j in res.BUDGETS["reverse_o"]], [(1, 1), (1, -1)]
        )
        plan, table = fixture()
        for e in range(4):
            scores = list(res.summaries(table, plan, 0, 2, e, 1))
            self.assertEqual(len(scores), 36)
            self.assertIn(("all", "exact", 1, 1, 0), scores)
            self.assertIn(("all", "binary", 0, 0, 1), scores)
            self.assertIn(("all", "leader", 0, 0, 1), scores)
