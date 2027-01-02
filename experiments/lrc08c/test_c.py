"""Synthetic comparisons of signs, leader IDs and sampled intervals at two precisions."""

import sys
import unittest
from pathlib import Path
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_c as c
import widths as w
from transitions import Pair
from test_boundary import LAB, GOOD, BAD, OTHER, sample


class FixedPlan(unittest.TestCase):
    def test_budget(self):
        self.assertEqual(c.EXTRA, 2071600)
        self.assertEqual(c.CHECK_COST, 20)
        self.assertEqual(c.remaining(0), 900000)
        self.assertEqual(c.remaining(90000), 135800)
        for k in (13580, 50000, 90000):
            self.assertEqual(c.extra_cost(c.remaining(k), k), 2071600)
            with self.assertRaises(ValueError):
                c.extra_cost(c.remaining(k) + 1, k)
        for n, k in [(900001, 0), (-1, 0), (0, 90001), (0, -1), (0, 0.5)]:
            with self.assertRaises(ValueError):
                c.extra_cost(n, k)

    def test_grid(self):
        self.assertEqual(c.bounds(0, 1), (0, 1))
        self.assertEqual(c.bounds(15, 16), (0, 16))
        self.assertEqual(c.bounds(16, 16), (16, 32))
        self.assertEqual(c.bounds(65535, 1024), (64512, 65536))
        for x, y in [(-1, 1), (10, 32), (65536, 1), (1.5, 16), (4, True)]:
            with self.assertRaises(ValueError):
                c.bounds(x, y)

    def test_all_enclosing_ticks_are_measured(self):
        for deep in [True, False]:
            for left in (0, 15, 16, 127, 1023, 3947, 65535):
                obs = sample(lambda i: BAD if i <= left else GOOD, deep)
                for width in c.WIDTHS:
                    self.assertTrue(set(c.bounds(left, width)) <= obs.keys())


class Precision(unittest.TestCase):
    def test_endpoint_totals(self):
        b = defaultdict(Counter)
        w.endpoint(b, LAB, "arc", BAD, OTHER)
        self.assertEqual(
            b["all", "all"],
            Counter(
                pairs=1,
                max_abs_L=2,
                max_abs_JS=abs(0.03 - 0.02),
                binary_changed=2,
                leader_changed=2,
            ),
        )
        self.assertEqual(b["short", "arc"], b["short", "all"])

    def test_side_denominators(self):
        obs = {0: BAD, 5: BAD, 6: GOOD, 16: OTHER}
        b = defaultdict(Counter)
        w.count(b, LAB, "AB", 5, obs, [BAD, OTHER], 1)
        w.count(b, LAB, "AB", 5, obs, [BAD, OTHER], 16)
        for width in [1, 16]:
            self.assertEqual(b["all", "all", "binary", width]["agreed"], 2)
            self.assertEqual(b["short", "AB", "leader", width]["changed"], 2)
            self.assertEqual(b["all", "AB", "leader", width]["agreed"], 1)
        self.assertEqual(b["short", "all", "leader", 1]["different"], 1)
        self.assertEqual(b["short", "all", "leader", 16]["different_fp64_ends"], 1)
        self.assertEqual(b["short", "all", "leader", 16]["different"], 0)
        self.assertEqual(b["all", "all", "leader", 16]["eligible"], 1)

    def test_unchanged_side_and_order(self):
        b = defaultdict(Counter)
        w.count(b, LAB, "BD", 0, {0: OTHER, 1: GOOD}, [GOOD, OTHER], 1)
        self.assertEqual(b["all", "all", "leader", 1]["different"], 1)
        self.assertNotIn(("all", "all", "binary", 1), b)

    def test_sign_tie(self):
        tied = Pair(0, -2, 30, 20, 0.02)
        b = defaultdict(Counter)
        w.count(b, LAB, "arc", 0, {0: tied, 1: OTHER}, [OTHER, OTHER], 1)
        self.assertEqual(b["short", "arc", "binary", 1]["different"], 1)

    def test_reference_join(self):
        keys = (LAB.trial, "AB", 15, 16, 0)
        row = list(map(str, (*keys, *GOOD)))
        self.assertEqual(w.reference(iter([row]), LAB, *keys), GOOD)
        for rows in [
            [],
            [row[:-1]],
            [row + [""]],
            [["0", *row[1:]]],
            [row[:3] + ["1"] + row[4:]],
        ]:
            with self.assertRaises(ValueError):
                w.reference(iter(rows), LAB, *keys)

    def test_invalid_leader_and_js(self):
        for bad in [
            (1, -2, 20, 20, 0.1),
            (1, -2, 10, 20, "nan"),
            (1, 1, 50304, 30, 0.1),
        ]:
            with self.assertRaises(ValueError):
                w.pair(bad, LAB)
