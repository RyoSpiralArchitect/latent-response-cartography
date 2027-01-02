"""Paired order checks on synthetic examples and intervals."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import order as o


class SameTarget(unittest.TestCase):
    def test_identical_multiset(self):
        rows = [(j, 27, (j % 2 if j < 5 else 1), 42) for j in range(12)]
        other = [rows[j] for j in (0, 2, 1, 4, 3, 5, 6, 8, 7, 10, 9, 11)]
        a, b = [sum(r, ()) for r in (rows, other)]
        self.assertEqual(o.permutation(a, b), (rows, other))
        with self.assertRaises(ValueError):
            o.permutation(a, b[:12] + b[8:12] + b[16:])
        with self.assertRaises(ValueError):
            o.permutation(a, a)

    def test_choice_and_leader(self):
        left = {j: (-1, 2, 12, 11) for j in o.q.GRID}
        right = left.copy()
        right[1024] = (-1, 2, 12, 35)
        right[65536] = (-1, -2, 12, 12)
        r = o.agreement(left, right, (12, 11), -1)
        self.assertEqual(
            (r["leader_different"], r["leader_first"], r["leader_end"]), (2, 1024, 1)
        )
        self.assertEqual((r["binary_different"], r["binary_first"]), (1, 65536))
        del right[2048]
        with self.assertRaises(ValueError):
            o.agreement(left, right, (12, 11), -1)

    def test_matching_width_and_disjointness(self):
        self.assertEqual(o.gap((0, 1), (1, 2)), 0)
        self.assertEqual(o.gap((6, 7), (1, 2)), 4)
        checks = []
        primary = []
        for entry in (16, 1025):
            obs, prev = {}, {}
            for w in o.WIDTHS:
                for t in o.c.bounds(entry - 1, w):
                    ids = (11, 12) if t >= entry else (11, 11)
                    obs[t] = (1, -1, *ids)
                    prev[entry - 1, w, t] = ids
            checks.append(prev)
            primary.append(obs)
        r = o.paired(*primary, 16, 1025, checks)
        self.assertEqual(
            (r["gap_ticks"], r["both1024"], r["apart1024"], r["apart128"]),
            (1008, 1, 0, 1),
        )
        checks[1][1024, 128, 1152] = (13, 12)
        self.assertEqual(o.paired(*primary, 16, 1025, checks)["both128"], 0)
        primary[0][128] = (1, -1, 34, 12)
        self.assertEqual(
            o.paired(
                *primary,
                16,
                1025,
                [checks[0], {**checks[1], (1024, 128, 1152): (11, 12)}],
            )["both128"],
            0,
        )
