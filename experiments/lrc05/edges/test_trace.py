"""Count identities even when totals do not change."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace_edges as t


def sample(missing, sgn):
    return {
        (i, p, n): {b: (i != missing, sgn, False) for b in ("A", "B")}
        for i in range(96)
        for _, p, n in t.ec.EDGES
    }


class Matched(unittest.TestCase):
    def test_equal_totals_different_members(self):
        r = t.trace(sample(0, 1), sample(1, -1))
        self.assertEqual(
            (r["clean"], r["both"], r["common"], r["lost"], r["added"]),
            (380, 380, 376, 4, 4),
        )
        self.assertEqual(
            (r["pos_to_pos"], r["pos_to_neg"], r["reversed"]), (0, 376, 768)
        )
        self.assertEqual((r["planes_0"], r["planes_4"]), (1, 95))

    def test_one_bank_disagrees(self):
        w = sample(0, -1)
        w[1, 0, 1]["A"] = (True, 1, False)
        r = t.trace(sample(0, 1), w)
        self.assertEqual((r["common"], r["pos_to_neg"], r["reversed"]), (380, 379, 767))

    def test_missing_edge(self):
        w = sample(0, -1)
        del w[1, 0, 1]
        with self.assertRaises(ValueError):
            t.trace(sample(0, 1), w)
