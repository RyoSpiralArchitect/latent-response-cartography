"""Invariance of the unsigned readers and a worst-case quantization check."""

import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import precision as p


class Readouts(unittest.TestCase):
    def test_only_magnitudes(self):
        a = [[[1, 4], [5, 7]], [[4, 2], [5, 7]]]
        b = [[[0, 8], [6, 5]], [[0, 7], [7, 4]]]
        self.assertEqual(p.strength(a), 5)
        self.assertEqual(p.strength(b), 3)
        for reader in p.METHODS:
            self.assertEqual(p.classify(a, b, reader), 1)
            self.assertEqual(p.classify(b, a, reader), -1)
            self.assertEqual(p.classify(a, a, reader), 0)
            for x in (a[::-1], [q[::-1] for q in a], [[w[::-1] for w in q] for q in a]):
                self.assertEqual(p.classify(x, b, reader), 1)

    def test_only_common_shift(self):
        a = [[[1, 2], [3, 4]], [[6, 7], [-2, -1]]]
        self.assertEqual(p.strength(a), 0)

    def test_disappears_after_rounding(self):
        a = [[[1.04, 1], [0, 0]], [[1, 1], [0, 0]]]
        b = [[[0, 0], [0, 0]], [[0, 0], [0, 0]]]
        self.assertEqual(p.classify(a, b, "odds"), 1)
        self.assertEqual(p.classify(a, b, "0.1"), 0)

    def test_rounding_bound(self):
        rng = random.Random(22233)

        def group():
            return [
                [[rng.uniform(-5, 5) for _ in range(2)] for _ in range(2)]
                for _ in range(2)
            ]

        for delta in p.SCALES:
            for _ in range(1000):
                a, b = group(), group()
                if abs(p.strength(a) - p.strength(b)) > 8 * delta:
                    self.assertEqual(
                        p.classify(a, b, "odds"), p.classify(a, b, str(delta))
                    )


if __name__ == "__main__":
    unittest.main()
