"""LRC-05. Toy counterexamples for the four-point decomposition."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import square05 as sq


class Corners(unittest.TestCase):
    def test_constant_makes_every_pair_agree(self):
        for a in sq.AXES:
            self.assertEqual(sq.split([0.75] * 4, a), [0.75, 0, 0, 0])

    def test_switch_changes_which_coordinate_is_named(self):
        x = [1, -1, -1, 1]
        self.assertEqual(sq.split(x, "u"), [0, 1, 0, 0])
        self.assertEqual(sq.split(x, "w"), [0, 0, 1, 0])

    def test_both_coordinates_and_interaction(self):
        self.assertEqual(sq.split([15, -5, 9, -15], "u"), [1, -1, 4, 11])
        self.assertEqual(sq.split([15, -5, 9, -15], "w"), [1, 4, -1, 11])

    def test_uniform_shared_effect_survives_repairing(self):
        self.assertEqual(sq.products([2] * 8, [3] * 8), (6, 6, 0))

    def test_anticorrelation(self):
        self.assertEqual(sq.products([1, 2, 3], [3, 2, 1]), (10 / 3, 13 / 3, -1))

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            sq.split([1, 0, 0], "w")
        with self.assertRaises(ValueError):
            sq.products([1, 2], [1])
