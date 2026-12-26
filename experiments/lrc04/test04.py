"""LRC-04 design, scoring, counterfactual and decision checks, no weights."""

import sys
import unittest
from pathlib import Path
from itertools import product

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze04 as a
import prior04
from analyze04 import r, l


class ProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = l.manifest()

    def test_population(self):
        self.assertEqual(len(self.plan["frames"]), 22)
        self.assertEqual(len(set(l.GRID) & set(l.CROSSED)), 4)
        self.assertEqual(len(set(l.CELLS)), 28)
        self.assertEqual(
            sum(
                len(r.direct(k, c))
                for k, _, c in product(range(l.N), l.FAMILIES, l.CELLS)
            ),
            224,
        )
        self.assertEqual(l.ROWS, 98560)

    def test_novelty(self):
        old = prior04.earlier()
        used = set()
        tails = set()
        for f in self.plan["frames"]:
            words = [
                v
                for field in (
                    "keys",
                    "fill",
                    "spacers",
                    "extra",
                    "words",
                    "labels",
                    "partial",
                )
                for v in f[field]
            ]
            self.assertEqual(len(words), 79)
            self.assertTrue(not (set(words) & (used | old)))
            self.assertNotIn(212, f["bytes"])
            tails.update(f["bytes"])
            used.update(words)
        self.assertEqual(len(used), 79 * 22)
        self.assertEqual(len(tails), 44)
        self.assertFalse(used & tails)

    def test_physical_positions_and_answers(self):
        # Infer each answer from the two matching demonstrations.
        for ident, (x, y), seqs in l.batches(self.plan):
            k, family, d, q, u, v = ident
            frame = self.plan["frames"][k]
            for i, seq in enumerate(seqs):
                key = seq[80 + v]
                end = seq[-1]
                self.assertEqual(len(seq) - 1, 80 + v + q + 1)
                self.assertEqual(frame["keys"][i % 10], key)
                self.assertEqual(end, l.candidates(frame, family)[1][i // 40])
                demo = [
                    (seq[j + u], seq[j + u + d + 1], seq[j + u + d + 2])
                    for j in range(0, 80, 10)
                ]
                answers = [z for t, e, z in demo if (t, e) == (key, end)]
                if i % 10 >= 2:
                    self.assertFalse(answers)
                else:
                    target = (x, y)[(i % 10) ^ (i // 40) ^ ((i // 20) % 2)]
                    self.assertEqual(answers, [target] * 2)
                    self.assertEqual(
                        sum(seq[h : h + 2] == seq[-2:] for h in range(79)),
                        2 if d == q == 0 else 0,
                    )

    def test_query_exchange(self):
        for ident, _, seqs in l.batches(self.plan):
            q = ident[3]
            for start in range(0, 80, 10):
                for i, j in ((0, 1), (2, 6), (3, 7), (4, 8), (5, 9)):
                    left, right = seqs[start + i], seqs[start + j]
                    self.assertEqual(
                        [
                            idx
                            for idx, (s, t) in enumerate(zip(left, right, strict=True))
                            if s != t
                        ],
                        [len(left) - 2 - q],
                    )

    def test_slot_multiset(self):
        f = self.plan["frames"][0]
        canon = l.batch(f, "byte", l.canonical(4, 4))
        for c in l.CELLS:
            for x, y in zip(canon, l.batch(f, "byte", c), strict=True):
                for j in range(0, 80, 10):
                    self.assertCountEqual(x[j : j + 10], y[j : j + 10])
                if c in l.GRID:
                    self.assertCountEqual(x[80:], y[80:])


class ScoreTests(unittest.TestCase):
    def odds(self):
        return [
            (1 if (i // 40 + i // 20 % 2 + i % 10) % 2 == 0 else -1)
            if i % 10 < 2
            else 0
            for i in range(80)
        ]

    def test_common_and_null_motions(self):
        z = self.odds()
        self.assertEqual(r.signed(z), 1)
        self.assertEqual(r.signed([-x for x in z]), -1)
        self.assertEqual(r.signed([x + i // 10 for i, x in enumerate(z)]), 1)
        copied = [
            z[i - i % 10 + int(i % 10 >= 6)] if i % 10 >= 2 else x
            for i, x in enumerate(z)
        ]
        self.assertEqual(r.signed(copied), 0)
        self.assertEqual(r.signed([100] * 80), 0)

    def test_bad_values_and_gates(self):
        for v in ([0] * 79, [1] * 10 + [float("nan")] * 70):
            with self.assertRaises(ValueError):
                r.signed(v)
        stats = {k: dict(low=1, high=2) for k in ("J", "E_h2", "E_h7", "H")}
        self.assertEqual(r.winner(stats), 7)
        stats["H"] = {"low": -1, "high": 0}
        self.assertIsNone(r.winner(stats))
        stats["H"]["high"] = -0.1
        self.assertEqual(r.winner(stats), 2)
        stats["E_h2"]["low"] = 0
        self.assertIsNone(r.winner(stats))
        stats["E_h2"]["low"] = 1
        stats["J"]["low"] = 0
        self.assertIsNone(r.winner(stats))

    def test_mixed_predictions(self):
        for a1, b1, name in (
            (2, 7, "query"),
            (7, 2, "examples"),
            (7, 7, "both_far_for_2"),
            (2, 2, "both_near_for_7"),
        ):
            w = {
                c: {(1, 1): 7, (1, 4): a1, (4, 1): b1, (4, 4): 2}.get(c[:2])
                for c in l.CELLS
            }
            self.assertEqual(r.decide(w)["pattern"], name)
            self.assertTrue(r.decide(w)["anchor_support"])
            w[(1, 1, 0, 0)] = 2
            self.assertFalse(r.decide(w)["anchor_support"])
            self.assertEqual(r.decide(w)["pattern"], name)
            w[l.canonical(1, 4)] = None
            self.assertIsNone(r.decide(w)["pattern"])
            w[l.canonical(1, 1)] = None
            self.assertFalse(r.decide(w)["diagonal_support"])

    def test_separate_baselines(self):
        scores = dict(
            clean=1,
            h7=-1,
            h2=1,
            soft=5,
            soft2=1,
            soft7=3,
            shift=-7,
            shift2=-1,
            shift7=-3,
        )
        s = r.estimates(scores)
        self.assertEqual(s["H"], 1)
        self.assertEqual(s["E_soft2"], 2)
        self.assertEqual(s["H_soft"], -1)
        self.assertEqual(s["E_shift7"], -2)
        self.assertEqual(s["H_shift"], 1)

    def test_choices(self):
        rows = [
            dict(clean=(t, 10 if t > 0 else 20, 0), h7=(-t, 20 if t > 0 else 10, 0.2))
            for t in self.odds()
        ]
        original = a.behavior(rows, "clean", 10, 20)
        swapped = a.behavior(rows, "h7", 10, 20)
        self.assertEqual(
            (original["four_choice"], original["four_top"], original["hits"]),
            (4, 4, 16),
        )
        self.assertEqual(
            (
                swapped["four_choice"],
                swapped["correct"],
                swapped["changed"],
                swapped["flipped"],
            ),
            (0, 0, 16, 16),
        )
        rows[0]["clean"] = (0, -1, 0)
        self.assertEqual(a.behavior(rows, "clean", 10, 20)["four_choice"], 3)
        self.assertEqual(a.behavior(rows, "clean", 10, 20)["unchanged"], 15)

    def test_malformed_row(self):
        ident = tuple(range(10))
        row = list(map(str, ident)) + ["1.2", "6", "0"] * 4 + [""] * (len(r.DETAIL) * 3)
        a.parse(row, ident, 6, 7, r.MAIN)
        for i, v in (
            (0, "1"),
            (10, "nan"),
            (10, "-1"),
            (11, "50304"),
            (12, "0.1"),
            (15, "3"),
            (-1, "1"),
        ):
            bad = list(row)
            bad[i] = v
            with self.assertRaises(ValueError):
                a.parse(bad, ident, 6, 7, r.MAIN)

    def test_coverage(self):
        ids = [(k, f, *c) for k, f, c in product(range(22), l.FAMILIES, l.CELLS)]
        direct = [(*t, m) for t in ids for m in r.direct(t[0], t[2:])]
        checks = [[*t, *([0.0] * (3 if t[2:] in l.CORNERS else 1))] for t in ids]
        meta = {"control_checks": checks, "direct_checks": [[*t, 0.0] for t in direct]}
        a.controls(meta, set(ids), set(direct))
        for bad in (
            checks[:-1],
            checks + [checks[0]],
            [[*checks[0][:-1], 1e-4]] + checks[1:],
        ):
            with self.assertRaises(ValueError):
                a.controls(dict(meta, control_checks=bad), set(ids), set(direct))


if __name__ == "__main__":
    unittest.main()
