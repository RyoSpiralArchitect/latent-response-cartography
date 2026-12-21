"""Post hoc paired readers and the difference between signs and magnitudes."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_swaps as swaps
from test_factorial import sample


class Compare(unittest.TestCase):
    def test_vote_ignores_global_sign(self):
        a, b, c, d = sample([2, -2, -2, 2])
        self.assertEqual(swaps.vote(a, b, 0), 1)
        self.assertEqual(swaps.vote(c, d, 0), 1)
        self.assertEqual(swaps.vote(a, b, 1), -1)
        self.assertEqual(swaps.vote(a, d, 0), 0)

    def test_all_queries_must_stay_fixed(self):
        a = sample([1, 0, 0, 1])
        b = sample([-1, 1, 1, -1])
        self.assertTrue(swaps.fixed_choices(a, b))
        b[3]["q", "d"] = (10, 179)
        self.assertFalse(swaps.fixed_choices(a, b))
        b[3]["q", "d"] = (-10, 101)
        self.assertFalse(swaps.fixed_choices(a, b))

    def test_changes_in_direction_need_not_change_choices(self):
        def row(u):
            x = sample([u, -u, -u, u])
            return (0, "draw", 0, 0), x, swaps.factorial.contrast(x, 0)

        clean = [row(1)] * 704
        changed = [row(-1)] * 704
        r = swaps.compare(changed, clean)[0]
        self.assertTrue(r["across_lists"] and r["positive_to_negative"])
        self.assertEqual(r["opposite_D"], 4)
        self.assertEqual(r["same_vote"], 2)


if __name__ == "__main__":
    unittest.main()
