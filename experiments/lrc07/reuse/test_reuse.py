"""Synthetic gates and geometric/presentation invariants. No trained weights."""

from collections import Counter
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_reuse as d
import score_reuse as s


class Reuse(unittest.TestCase):
    def test_information(self):
        co = d.coefficients()
        self.assertEqual(len(co), 192)
        first = d.proposed(co, 95)
        self.assertNotIn("truth", first)
        self.assertEqual(first["next"], co[0, "map"])
        self.assertAlmostEqual(
            sum(x * y for x, y in zip(first["read"], first["turn"], strict=True)), 0
        )
        self.assertEqual(sum(not any(d.proposed(co, i)["read"]) for i in d.GROUPS), 19)
        self.assertEqual(d.extrema([(42, 0), (23, 0), (10, 0)]), (10, 10))
        self.assertEqual(
            d.extrema([(3, 0.8), (31, 0.8), (20, -0.5), (19, -0.5)]), (3, 19)
        )

    def test_pairs(self):
        fr = d.frames()[4, 3]
        for cell in d.r.LISTS:
            short = d.stem(fr, "short", cell)
            long = d.stem(fr, "padded", cell)
            self.assertEqual(
                short, [long[j + k] for j in range(0, 96, 8) for k in (2, 4, 5, 7)]
            )
            self.assertEqual(d.answer(fr, "short", cell), d.a.answers(fr, cell))
            self.assertEqual(d.answer(fr, "padded", cell), d.a.answers(fr, cell))
        self.assertEqual(set(d.assignments()), set(range(6144)))
        self.assertEqual(d.PROMPTS, 221184)

    def test_blind(self):
        t = s.confirm((1, 1, 1), (3.0, 1.0, 90, 90), 1, 90, 25)
        self.assertEqual(
            [t[k] for k in ("hit", "binary", "silent_hit", "leader")], [1, 1, 1, 1]
        )
        self.assertEqual(
            s.confirm((0, 0, 0), (0.0, 0.0, 12, 12), -1, 12, 10)["binary"], 0
        )
        with self.assertRaises((ValueError, AssertionError)):
            s.confirm((-1, 1, 1), (3.0, 1.0, 90, 90), 1, 90, 25)

    def test_decisions(self):
        records = {
            k: Counter(binary=16, hit=8, leader=4)
            for k in itertools.product(d.GROUPS, d.STYLES, d.MODES, d.METHODS, d.r.ARMS)
        }
        main = Counter(
            binary=24, hit=14, leader=14, both_top=4, reversed_top=2, top_reverse=2
        )
        for i in d.GROUPS:
            records[i, "short", "wide", "read", "map"] = main
        good = s.compare(records, 40)
        self.assertTrue(good["primary"] and good["stronger"])
        self.assertFalse(
            good["settings"]["short"]["word"]["gates"]["binary"]["supported"]
        )
        self.assertEqual(
            good["settings"]["short"]["wide"]["estimates"]["hit_rate"]["count"], 96 * 14
        )
        # Shared format change remains, differential effect vanishes.
        for i in d.GROUPS:
            records[i, "padded", "wide", "turn", "map"]["binary"] = 8
        common = s.compare(records, 40)
        self.assertTrue(common["primary"])
        self.assertFalse(common["stronger"])
        main["top_reverse"] = 4
        main["binary"] = 16
        ans = s.decision(records, "short", "wide", 40)
        self.assertEqual(
            [v["supported"] for v in ans["gates"].values()], [False, False, True]
        )
        for i in d.GROUPS:
            records[i, "short", "wide", "next", "map"]["hit"] = 14
        self.assertFalse(
            s.decision(records, "short", "wide", 40)["gates"]["hit"]["supported"]
        )


if __name__ == "__main__":
    unittest.main()
