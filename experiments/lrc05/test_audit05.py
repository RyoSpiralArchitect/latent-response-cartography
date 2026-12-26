"""Failure cases for the separate read from the demonstration slots."""

import itertools
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit05 as a

p = a.plan


class OutsideCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = p.manifest()

    def test_polarities(self):
        for fr in self.plan["frames"]:
            for axis, kind, m, o in p.LISTS:
                signs = a.polarity(fr, axis, kind, m, o)
                if kind == "flat":
                    self.assertEqual(signs, {"u": m * o, "w": -m * o})
                else:
                    self.assertEqual(
                        signs,
                        {axis: m * o * (fr["split_sign"] if kind == "split" else 1)},
                    )

    def test_mutated_example(self):
        fr = self.plan["frames"][0]
        seq = p.templates(fr, "u", "map", 1, 1)
        idx = seq.index(-5) + 3
        self.assertEqual(seq[idx], fr["names"][0])
        seq[idx] = fr["names"][1]
        with patch.object(p, "templates", return_value=seq):
            with self.assertRaisesRegex(ValueError, "cue map"):
                a.polarity(fr, "u", "map", 1, 1)

    def test_polarity_reversal_in_second_bank(self):
        scores = {}
        for f, v, arm in itertools.product(range(8), range(2), p.ARMS):
            scores[f, 1, "u", v, arm] = (-1) ** (v + int(f >= 4)) if arm == "map" else 0
        self.assertEqual(a.classify(scores, 1, "u", 0, 1), (-1, None))

    def test_null_cancellation_is_not_smallness(self):
        scores = {}
        for f, k in itertools.product(range(4), p.ARMS):
            scores[f, 1, "u", 0, k] = 0.3 if k == "map" else (-1) ** f
        self.assertEqual(a.one_point(scores, range(4), 1, "u", 0), (0, 0.3))
