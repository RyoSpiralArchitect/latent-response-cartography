"""Synthetic alternatives, geometric invariants and fail-closed archive checks."""

import itertools
import math
from pathlib import Path
from random import Random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan08 as a
import score08 as s
import effects08 as e


def hypothetical(core, turned=False, reject_fresh=False):
    base = {}
    for i, style, arm, key in itertools.product(a.GROUPS, a.STYLES, a.ARMS, a.METHODS):
        active = (
            arm == "map"
            and (key == "read" or turned)
            and not (style == "fresh" and reject_fresh)
        )
        for name, value in zip(a.PRIMARY, core, strict=True):
            count = 16 + (value * (1 + i % 2) if active else 0)
            base[i, style, arm, key, name] = dict(pairs=16, binary=count)
    return e.analyze(base, 120)[1]


class Geometry(unittest.TestCase):
    def test_cartesian(self):
        a0, b, c, d = a.GRID[:4]
        self.assertEqual((a0.m, b.m, c.m, d.m), (a.M0, a.M0, a.M1, a.M1))
        self.assertEqual(
            (a0.h, b.h, c.h, d.h), (1 / 64, 1 / math.sqrt(2), 1 / 64, 1 / math.sqrt(2))
        )
        self.assertAlmostEqual(a0.rho, 1)
        self.assertAlmostEqual(d.rho, 1)
        self.assertGreater(b.rho, 1)
        self.assertLess(c.rho, 1)
        self.assertEqual(len([v for v in a.GRID if v.m == a.M0]), 5)
        self.assertEqual(len([v for v in a.GRID if v.m == a.M1]), 5)

    def test_polar(self):
        for v in a.GRID[:4]:
            ray = [q for q in a.GRID if q.ray == v.name]
            self.assertEqual(len(ray), 3)
            self.assertEqual({q.scale for q in ray}, {"low", "unit", "high"})
            for q in ray:
                self.assertAlmostEqual(q.m * v.h, v.m * q.h)
                self.assertAlmostEqual(
                    q.rho,
                    {"low": a.GRID[2].rho, "unit": 1, "high": a.GRID[1].rho}[q.scale],
                )

    def test_reuse(self):
        ids = a.assignments()
        self.assertEqual(set(ids), set(range(9216)))
        for t, old in a.old.assignments().items():
            self.assertEqual(ids[t], old)
        self.assertEqual(len(set(ids.values())), 9216)
        self.assertEqual(a.PROMPTS, 663552)
        self.assertEqual(len(a.ACTIONS), 36)
        self.assertEqual(sum(not any(v["turn"]) for v in a.actions().values()), 19)


class Contrasts(unittest.TestCase):
    def test_path_identity(self):
        for cells in itertools.product((0, 1, 16, 32), repeat=4):
            r = e.contrasts(cells)
            self.assertEqual(r["advantage"], r["distance_share"] - r["midpoint_share"])
            self.assertEqual(r["total"], r["distance_share"] + r["midpoint_share"])
            self.assertEqual(
                r["interaction"], cells[3] - cells[2] - cells[1] + cells[0]
            )

    def test_alternatives(self):
        for vals, winner in [
            ([0, 5, 0, 6], "distance"),
            ([0, 0, 5, 6], "midpoint"),
            ([0, 0, 0, 6], "withheld"),
        ]:
            result = hypothetical(vals)
            self.assertEqual(result["larger"], winner)
            self.assertTrue(result["gates"]["interaction"]["positive"])
        self.assertTrue(hypothetical([0, 5, 4, 6])["gates"]["interaction"]["negative"])

    def test_negative_controls(self):
        for kwargs in ({"turned": True}, {"reject_fresh": True}):
            self.assertEqual(hypothetical([0, 5, 0, 5], **kwargs)["larger"], "withheld")
        result = hypothetical([0, 0, 0, 0])
        self.assertFalse(
            any(flag for z in result["gates"].values() for flag in z.values())
        )

    def test_maximum_and_draw_order(self):
        samples = {"a": [0, 1, 2, 2], "b": [1, -1, 0, 0], "other": [8, 0, 0, 10]}
        result, crit = e.bootstrap(samples, {"a", "b"}, 2, 200)
        rnd = Random(a.SEED)
        maxima = []
        for _ in range(200):
            idx = rnd.choices(range(4), k=4)
            z = []
            for key, err in (("a", math.sqrt(2.75)), ("b", math.sqrt(2))):
                col = samples[key]
                z.append(abs(sum(col[i] for i in idx) - sum(col)) / err)
            maxima.append(max(z))
        self.assertEqual(crit, sorted(maxima)[189])
        self.assertEqual(result["a"]["estimate"], 5 / 8)
        self.assertIsNone(result["other"]["sim_low"])
        self.assertAlmostEqual(result["a"]["sim_low"], (5 - crit * math.sqrt(2.75)) / 8)
        with self.assertRaises(ValueError):
            e.bootstrap({"a": [1, 2], "b": [0]}, {"a"}, 2, 40)

    def test_small_separate_from_sign(self):
        rows = {
            (k, t, c): dict(sim_low=-0.01, sim_high=0.019, se=0.001)
            for k, t, c in itertools.product(a.STYLES[:2], e.SCALES[:2], e.KEYS)
        }
        g = e.decide(rows)["gates"]["midpoint_near"]
        self.assertEqual(g, dict(positive=False, negative=False, small=True))
        rows["fresh", "minus_turn", "midpoint_near"]["sim_high"] = 0.021
        self.assertFalse(e.decide(rows)["gates"]["midpoint_near"]["small"])


class Observation(unittest.TestCase):
    def test_07d_mismatch(self):
        row = (1.0, -1.0, 21, 22, 0.002)
        self.assertEqual(s.check_replay(row, row), (0.0, 0.0))
        for bad in (
            (-1, 1, 21, 22, 0.002),
            (1, -1, 21, 23, 0.002),
            (1, -1, 21, 22, 0.002001),
            (1.00001, -1, 21, 22, 0.002),
        ):
            with self.assertRaises(ValueError):
                s.check_replay(row, bad)
        with self.assertRaises(ValueError):
            s.check_replay((1e-12, *row[1:]), (-1e-12, *row[1:]))

    def test_validity(self):
        for k, bad in ((2, "nan"), (3, "-inf"), (4, "-1"), (5, "50304"), (6, "0.7")):
            row = ["0", "A_read", "0", "0", "4", "4", "0"]
            row[k] = bad
            with self.assertRaises(ValueError):
                s.parse(row)

    def test_pair_geometry(self):
        for sign, pos, neg in itertools.product(
            (1, -1), (-3, -1, 0, 1, 3), (-3, -1, 0, 1, 3)
        ):
            counts, (g, b, js) = s.evaluate((pos, neg, 51, 51, 0.01), sign, 51, 47)
            self.assertEqual(
                counts["binary"], int(sign * pos > 0) + int(sign * neg < 0)
            )
            self.assertEqual(counts["both"], int(g > b))
            self.assertEqual(counts["leader"], 1)
            self.assertEqual(counts["both_top"], 0)
            self.assertEqual(js, 0.01)

    def test_invalid_key_pred_or_fallback(self):
        rows = [["1", name, "1", "1", "2", "2", "0"] for name in sorted(a.ACTIONS)]
        preds = [["1", name, "0", "1", "1"] for name in sorted(a.ACTIONS)]
        self.assertEqual(len(s.validate_trial(iter(rows), iter(preds), 1, True)), 36)
        preds[1][2] = "1"
        with self.assertRaises(ValueError):
            s.validate_trial(iter(rows), iter(preds), 1, True)
        preds[1][2] = "0"
        rows[0][5] = "3"
        with self.assertRaises(ValueError):
            s.validate_trial(iter(rows), iter(preds), 1, True)
        with self.assertRaises(ValueError):
            s.validate_trial(iter(rows[::-1]), iter(preds), 1, False)


if __name__ == "__main__":
    unittest.main()
