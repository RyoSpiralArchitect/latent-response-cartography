import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design06 as d


class TestDistance(unittest.TestCase):
    def test_select_largest_sufficient_distance(self):
        counts = [dict(k=i, eligible=129, planes=40) for i in d.STEPS]
        counts[1]["planes"] = 39
        counts[2]["eligible"] = 127
        counts[3]["eligible"] = 128
        self.assertEqual(d.choose(counts), dict(k=3, adequate=True))
        for row in counts[1:]:
            row["eligible"] = 120
        self.assertEqual(d.choose(counts), dict(k=6, adequate=False))
        with self.assertRaises(ValueError):
            d.choose(counts[::-1])

    def test_gate_includes_equalities(self):
        self.assertTrue(d.eligible(2, 2, 0.1, 0.1, 0.05))
        self.assertTrue(d.eligible(50276, 50276, 0.1, 0.1, 0.05))
        for args in [
            (1, 1, 0.1, 0.1, 0.05),
            (50277, 50277, 0.1, 0.1, 0.05),
            (2, 3, 0.1, 0.1, 0.05),
            (2, 2, 0.1, 0.09, 0.05),
            (2, 2, 0.1, 0.1, 0.051),
        ]:
            self.assertFalse(d.eligible(*args))

    def test_edges(self):
        self.assertEqual(d.EDGES, (("u", 0, 1), ("u", 3, 2), ("w", 0, 3), ("w", 1, 2)))
        xs = list(range(8))
        r = list(d.word_rows(1, [2, 6], xs, xs, xs))
        self.assertEqual(r[5], (1, 6, 1, 3, 2, 7, 6, 7, 6, 5))
