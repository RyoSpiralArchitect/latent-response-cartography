import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score06 as sc
import read06 as r
from score06 import h, p, d
from stats06 import interval


def fixture(reverse=1):
    plan = {
        "frames": [{"split_sign": (-1) ** f, "names": [13, 14, 15]} for f in range(8)]
    }
    table = {}
    for f in range(8):
        for _, _, axis, arm, m, o, q, k, j in h.keys(0, f):
            lo = 5 + m + o + 0.21 * p.side(j, "w")
            if arm == "map":
                lo += reverse * m * o * (0.8 + 0.03 * p.side(j, axis))
            if arm == "flat":
                lo += 0.4 * m * o * p.side(j, axis)
            table[f, axis, arm, m, o, q, k, j] = r.Read(lo, 13, 0.4, 0.01, 0.001)
    return plan, table


class Observer(unittest.TestCase):
    def test_strong_bias(self):
        plan, t = fixture()
        for e in range(4):
            scores, banks = sc.predict(t, plan, 0, e, 1, 2)
            self.assertTrue(
                all(
                    scores[name]
                    for name in ("axis", "positive", "success", "stable", "flat")
                )
            )
            self.assertFalse(scores["split"])
            self.assertAlmostEqual(banks[0]["map"]["Gc"], 0.03)
            self.assertAlmostEqual(banks[0]["map"]["Gr"], 0)
            self.assertEqual(sc.context(t, e, 1, 2)["strict"], 1)
        self.assertEqual(sc.binary(t, plan, 0, 1, 2)[0]["binary"], 64)

    def test_inversion_and_exchange(self):
        plan, t = fixture(-1)
        for e in range(4):
            hits, _ = sc.predict(t, plan, 0, e, 1, 2)
            self.assertEqual((hits["axis"], hits["success"]), (1, 0))
            pair, j = sc.examples(t, plan, 0, 1, 1, 2, e, "map")
            self.assertEqual(sc.observe(pair[::-1]).signed, 1 - j)
            self.assertEqual(sc.observe(pair).polarity, -1)

    def test_missing_frame_stability(self):
        pair = [[(0.0, 0.0, 1)] * 16 for _ in range(2)]
        pair[0][0] = (1.0, 0.0, 1)
        z = sc.grade(pair, 0, True)
        self.assertEqual((z["success"], z["stable"]), (1, 0))

    def test_tie(self):
        self.assertEqual(sc.pick(sc.EPS, 0), -1)
        self.assertEqual(sc.pick(0, -sc.EPS * 1.01), 1)
        self.assertEqual(sc.pick(0.2, -0.2), -1)

    def test_decision_controls(self):
        rows = [
            dict(q=1, k=2, plane=i, eligible=1, success=1, unsigned=0, split=0, flat=1)
            for i in range(d.N)
            for _ in range(2)
        ]
        self.assertTrue(sc.decision(rows, 100)["supported"])
        for field in ("unsigned", "split"):
            for z in rows:
                z[field] = 1
            self.assertFalse(sc.decision(rows, 100)["supported"])
            for z in rows:
                z[field] = 0
        rows[0]["flat"] = 0
        self.assertFalse(sc.decision(rows, 100)["supported"])
        empty = sc.decision([], 100)
        self.assertEqual(empty["empty"], 100)
        self.assertFalse(empty["supported"])
        self.assertEqual(interval(list(reversed(range(20000)))), [500, 19499])

    def test_reader(self):
        expected = next(h.keys(0, 0))
        row = list(map(str, (*expected, 1.0, 2, 0.1, 0.004, 0.003)))
        self.assertEqual(r.parse(row, expected), r.Read(1.0, 2, 0.1, 0.004, 0.003))
        for col, val in [(1, 3), (9, math.nan), (11, 0), (12, -1), (13, math.inf)]:
            bad = row.copy()
            bad[col] = str(val)
            with self.assertRaises(ValueError):
                r.parse(bad, expected)

    def test_panel(self):
        obj = h.manifest()
        for i in (0, d.N - 1):
            for f in range(8):
                fr = p.frame(obj, i, f)
                for q, k, j in h.QUERIES:
                    ids = h.suffix(fr, q, k, j)
                    self.assertEqual(ids[-q - 2], -1 - j - 4 * h.STEPS.index(k))
                    self.assertEqual(ids[-1], fr["names"][2])
                for a in p.AXES:
                    for m, o in sc.CELLS:
                        key = -(5 + p.key(a, 1))
                        first = p.templates(fr, a, "map", m, o)
                        answers = [
                            first[idx + 3] for idx, z in enumerate(first) if z == key
                        ]
                        self.assertEqual(answers, [fr["names"][int(m * o < 0)]] * 2)
