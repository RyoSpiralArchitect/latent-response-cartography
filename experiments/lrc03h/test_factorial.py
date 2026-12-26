"""Verify the four-list identities, including pure placement effects."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factorial as f


def sample(values):
    out = []
    for v in values:
        table = {}
        for t, s in (("p", 1), ("q", -1)):
            for label, m in zip("abcd", (1, -1, 0, 0), strict=True):
                table[t, label] = (10 + v * s * m, 101)
        out.append(table)
    return out


class Factorial(unittest.TestCase):
    def test_components(self):
        for i, col in enumerate(f.SIGNS):
            values = f.components(col)
            self.assertEqual(values[i], 1)
            self.assertEqual(sum(abs(v) for v in values), 1)

    def test_high_change_score_without_mapping(self):
        quartet = sample(f.SIGNS[1])
        r = f.contrast(quartet, 0)
        self.assertEqual(r["points_key"], 1)
        self.assertEqual(r["interaction"], 0)
        self.assertEqual(r["points_interaction"], 0.5)
        self.assertEqual(r["all_correct"], 0)

    def test_interaction_under_constant_choices(self):
        x = sample([2, -2, -2, 2])
        r = f.contrast(x, 0)
        self.assertEqual(r["interaction"], 2)
        self.assertTrue(r["all_correct"] and r["unchanged"] and r["fixed_both"])
        x[0]["p", "c"] = (10, 202)
        r = f.contrast(x, 0)
        self.assertTrue(r["fixed_choice"])
        self.assertFalse(r["fixed_both"] or r["unchanged"])
        self.assertEqual(f.contrast(x, 1)["interaction"], 0)

    def test_reversal_does_not_change_strength(self):
        a, b = [f.contrast(sample(v), 0) for v in ((2, -2, -2, 2), (-2, 2, 2, -2))]
        self.assertEqual(a["points_interaction"], b["points_interaction"])
        self.assertEqual(a["interaction"], -b["interaction"])

    def test_pure_additivity(self):
        rng = random.Random(243)
        for _ in range(1000):
            b, k, a = [rng.uniform(-1, 1) for _ in range(3)]
            vals = [
                b + left * k + right * a
                for left, right in zip(f.SIGNS[1], f.SIGNS[2], strict=True)
            ]
            self.assertAlmostEqual(f.components(vals)[3], 0)


if __name__ == "__main__":
    unittest.main()
