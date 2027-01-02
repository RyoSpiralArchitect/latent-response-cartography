"""Bounds refer to disjoint tick intervals, with one column per original frame cell."""

from collections import defaultdict
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as q
import locations as loc


class Coordinates(unittest.TestCase):
    def test_alignment(self):
        for i in loc.axes():
            a = loc.coordinate(i, "aim", 16384)
            b = loc.coordinate(i, "aim", 49152)
            c = loc.coordinate(i, "sham", 16384)
            e = loc.coordinate(i, "sham", 49152)
            self.assertEqual(a[:3], c[:3])
            self.assertEqual(a[3], -45)
            self.assertEqual(b[3], 45)
            self.assertAlmostEqual(a[4], -b[4])
            self.assertEqual(a[5], b[5])
            self.assertEqual(c[5], b[5])
            self.assertEqual(c[4], 0.0)
            self.assertEqual(c[-1], e[-1])
            self.assertGreater(a[-1], c[-1])
            self.assertLess(b[-1], c[-1])
            for k in (0, 32768, 65536):
                h = loc.coordinate(i, "AB", k)
                self.assertEqual(h[1], loc.coordinate(i, "CD", k)[1])
                self.assertAlmostEqual(h[2], loc.coordinate(i, "ray", k)[2])
                # Direct Euclidean distance using a basis along d.
                distance = math.hypot(
                    h[0] - 1 / math.sqrt(2),
                    h[1] * h[4] / 2 - 1 / math.sqrt(2),
                    h[1] * math.sqrt(1 - h[4] ** 2) / 2,
                )
                self.assertAlmostEqual(h[-1], distance)
        self.assertEqual(len(loc.axes()), 77)

    def test_projection_intervals(self):
        self.assertIsNone(loc.compare(1, 1))
        self.assertEqual(loc.compare(32768, 32768)[0], "distance")
        ab = q.geometry("AB", 32768)[1]
        cd = round(q.LIMIT * (ab * q.M1 / q.M0 - q.H0) / (q.H1 - q.H0))
        self.assertEqual(loc.compare(32768, cd)[0], "angle")
        self.assertEqual(loc.gap((0, 1), (1, 3)), (0, 3))
        self.assertEqual(loc.gap((5, 7), (1, 3)), (2, 6))
        self.assertEqual(loc.common_span([7, 7, 8, 7]), 0)
        self.assertEqual(loc.common_span([7, 8, 9, 10]), 2 / q.LIMIT)

    def test_first_and_last_common_ticks(self):
        def simulate(ks):
            table = {
                (n, "arc"): dict(binary="01", first_binary=k) for n, k in enumerate(ks)
            }
            edges = defaultdict(
                list, {(n, "arc", "binary"): [k - 1] for n, k in enumerate(ks)}
            )
            return loc.summarize([range(4)], table, edges, "arc", "binary")

        same = simulate([1, 1, 1, 1024])
        self.assertEqual((same["mixed_grid"], same["no_common"]), (0, 1))
        near = simulate([1024, 1024, 1024, 1025])
        self.assertEqual((near["mixed_grid"], near["no_common"]), (1, 0))
        end = simulate([64512, 65536, 65536, 65536])
        self.assertEqual((end["mixed_grid"], end["mixed_end"]), (1, 0))

    def test_short_return_between_common_points(self):
        table = {(i, "arc"): dict(binary="0") for i in range(4)}
        table[3, "arc"]["binary"] = "010"
        moved = defaultdict(list, {(3, "arc", "binary"): [1, 2]})

        def count():
            return loc.summarize([range(4)], table, moved, "arc", "binary")

        self.assertEqual(count()["mixed_grid"], 0)
        moved[3, "arc", "binary"] = [1, 1024]
        self.assertEqual(count()["mixed_grid"], 1)
        self.assertEqual(count()["median_span"], "")
