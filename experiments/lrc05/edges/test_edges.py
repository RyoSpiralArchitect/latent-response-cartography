"""What the edge observer can and cannot distinguish."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_edges as e

M = [1, -1, -1, 1] * 4


class EdgeObserver(unittest.TestCase):
    def test_constant_change(self):
        r = e.score([3] * 16, [1] * 16, M)
        self.assertEqual(e.vote(r, "single"), (16, 0))
        self.assertEqual(e.vote(r, "unsigned"), (1, 0))
        self.assertEqual(e.vote(r, "signed"), (0, 1))

    def test_equal_per_list_magnitude(self):
        r = e.score(M, [1] * 16, M)
        self.assertEqual(e.vote(r, "single"), (0, 16))
        self.assertEqual(e.vote(r, "unsigned"), (0, 1))
        self.assertEqual(e.vote(r, "signed"), (1, 0))

    def test_reversal_changes_sign_only(self):
        for polarity in (1, -1):
            r = e.score([polarity * x for x in M], [0] * 16, M)
            self.assertEqual(e.vote(r, "signed"), (1, 0))
            self.assertEqual(r["G1"], polarity)

    def test_unlabeled_lists(self):
        for x, y in [(M, [0] * 16), ([2] * 16, M)]:
            r, s = e.score(x, y, M), e.score(y, x, M)
            for level in e.LEVELS:
                a, b = e.vote(r, level)
                c, d = e.vote(s, level)
                self.assertEqual(b, d)
                self.assertEqual(a + b + c, 16 if level == "single" else 1)

    def test_missing(self):
        with self.assertRaises(ValueError):
            e.score(M, M[:-1], M)

    def test_geometry(self):
        coordinates = [(1, 1), (-1, 1), (-1, -1), (1, -1)]
        for a, p, n in e.EDGES:
            i = 0 if a == "u" else 1
            self.assertEqual((coordinates[p][i], coordinates[n][i]), (1, -1))
            self.assertEqual(coordinates[p][1 - i], coordinates[n][1 - i])
