import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import unchanged as c


class Decisions(unittest.TestCase):
    def test_strict(self):
        for a, b in [(1, 0.1), (-1, -1e-10)]:
            self.assertTrue(c.identical(a, b, 13, 13))
            self.assertFalse(c.identical(a, b, 13, 15))
            self.assertFalse(c.identical(a, -b, 13, 13))
        for a, b in [(0, 1), (1, 0), (0, 0)]:
            self.assertFalse(c.identical(a, b, 13, 13))

    def test_nested(self):
        whole, stable, both = list(c.aggregate(c.r.HERE / "data", "original"))
        for key in ("n", "planes", "A_map", "B_map", "both", "A_split", "B_split"):
            self.assertGreaterEqual(whole[key], stable[key])
            self.assertGreaterEqual(stable[key], both[key])
        self.assertEqual(
            (whole["A_map"], whole["B_map"], whole["both"]), (429, 394, 277)
        )
