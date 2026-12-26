"""Synthetic tests for the pre-specified decision and the archive reader."""

import itertools
import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read05
import schema05 as s
import score05 as sc
import synthetic05 as fake
from schema05 import p


def sample(x, background=0):
    return {"map": x, "split": background, "flat": 0}


def unit_response(jitter=False):
    data = {}
    for f, q, a, v in itertools.product(range(8), p.GAPS, p.AXES, range(8)):
        value = 0.5 if not jitter else (0.3, 0.3, 0.75, 0.75, 0.3, 0.3, 0.3, 0.3)[f]
        data[f, q, a, v] = sample(value * p.side(v, a))
    return data


def single():
    return {
        (0, v): dict(top=10 + int(v >= 2), margin=1, u_js_pair=0.02, w_js_pair=0.1)
        for v in range(4)
    }


class Decisions(unittest.TestCase):
    def test_direction_balancing(self):
        rows = [dict(lo=1e5 + 10 * m - 250 * o + 0.25 * m * o) for m, o in sc.ORDERS]
        self.assertEqual(sc.score(rows), 0.25)
        self.assertEqual(sc.score(rows, -1), -0.25)
        with self.assertRaises(ValueError):
            sc.score(rows[:-1])

    def test_margin_and_near(self):
        x = dict(top=2, margin=0.1)
        self.assertEqual(sc.word(x, x, 0.05), "near")
        self.assertEqual(sc.word(x, x, 0.0500001), "far")
        for t in (0, 1, 50277, 50303):
            self.assertEqual(sc.word(x, {**x, "top": t}, 0), "uncertain")
        self.assertEqual(sc.word(x, {**x, "top": 50276}, 0.01), "different")
        self.assertEqual(sc.word(x, {**x, "margin": 0.099}, 0), "uncertain")

    def test_strength(self):
        def apply(seq):
            return sc.strength([sample(x) for x in seq])[1]

        self.assertEqual(apply([0.1] * 4), "ok")
        self.assertEqual(apply([0.09] * 4), "weak")
        self.assertEqual(apply([0.04, 0.04, 0.5, 0.5]), "scatter")
        self.assertEqual(apply([-0.05, -0.3, -0.4, 0.4]), "ok")
        self.assertEqual(apply([-0.2, -0.3, 0.3]), "ok")
        self.assertEqual(sc.strength([sample(0.5, -0.5)] * 4)[1], "control")

    def test_scale_and_reversal(self):
        original = [(0.5, "ok"), (-1, "ok")]
        self.assertEqual(sc.two_banks([original, original])[-1], "opposite")
        self.assertEqual(sc.two_banks([original, original[::-1]])[-1], "transfer")
        self.assertEqual(
            sc.two_banks([original, [(0.24, "ok"), (-0.32, "ok")]])[-1], "transfer"
        )
        self.assertEqual(sc.compare((0.5, "ok"), (1.001, "ok")), "scale")

    def test_roles_change_without_new_words(self):
        pairs = sc.edge_rows(0, single(), unit_response())
        for r in pairs:
            self.assertEqual(r["oriented"], 1)
            self.assertEqual(r["leave_one"], "11111111")
            self.assertEqual(
                r["replicated"], "same" if r["edge"] != r["axis"] else "opposite"
            )
            self.assertEqual(r["case"], int(r["axis"] == "u"))
            self.assertEqual(r["via_midpoint"], int(r["edge"] != r["axis"]))

    def test_deletion_can_fail(self):
        pairs = sc.edge_rows(0, single(), unit_response(True))
        for r in pairs:
            self.assertIn(r["replicated"], ("same", "opposite"))
            self.assertEqual(r["leave_one"], "00111111")
            self.assertFalse(r["robust"])

    def test_plane_not_edge_threshold(self):
        for size in (9, 10):
            rows = []
            for i in range(96):
                current = single()
                if i >= size:
                    for vertex in current.values():
                        vertex["margin"] = 0.001
                rows.extend(sc.edge_rows(i, current, unit_response()))
            out = sc.decisions(rows, {1: True, 4: False})
            for h in ("h1", "h2"):
                self.assertEqual(out["1"][h]["retained"], 2 * size)
                self.assertEqual(out["1"][h]["support"], size >= 10)
                self.assertFalse(out["4"][h]["support"])

    def test_failure_after_screening(self):
        response = unit_response()
        for (f, q, a, v), record in response.items():
            if f >= 4:
                record["map"] *= -1
        rows = sc.edge_rows(0, single(), response)
        self.assertTrue(any(r["candidate"] for r in rows))
        self.assertTrue(all(r["replicated"] == "transfer" for r in rows))

    def test_gate_requires_both_banks(self):
        rows = [r for i in range(p.N) for r in sc.assignment(i, unit_response())]
        for r in rows:
            if r["bank"] == "B" and r["q"] == 1:
                r["D"] = 0
        # Identical samples are enough to test the strict lower bound.
        _, passed = sc.gates(rows, [[0]] * 20000)
        self.assertEqual(passed, {1: False, 4: True})


class Rows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = p.manifest()

    def test_indices(self):
        for name in s.FILES:
            self.assertEqual(sum(1 for _ in s.panels(name)), s.SIZE[name])
            header = s.header(name == "solo")
            self.assertEqual(len(set(header)), len(header))

    def test_bad_rows(self):
        key = next(s.panels("panel_A"))
        raw = list(map(str, (*key, *fake.trial(*key))))
        names = s.header()
        row = read05.parse(raw, key, names, self.plan)
        self.assertTrue(math.isfinite(row["w_random_js"]))
        for col, bad in [
            ("plane", 1),
            ("top", 50304),
            ("entropy", "nan"),
            ("u_aligned_js", 0.8),
            ("w_distance", -0.2),
            ("u_projection", 4),
            ("u_full_lo", "inf"),
        ]:
            altered = raw.copy()
            altered[names.index(col)] = str(bad)
            with self.assertRaises(ValueError):
                read05.parse(altered, key, names, self.plan)

    def test_no_midpoint_interventions(self):
        key = (0, 0, 4)
        raw = list(map(str, (*key, *fake.single(*key))))
        read05.parse(raw, key, s.header(True), self.plan)
        raw[-1] = "0"
        with self.assertRaises(ValueError):
            read05.parse(raw, key, s.header(True), self.plan)

    def test_two_directions_match(self):
        block = {}
        for i in range(4):
            key = (0, 0, i)
            block[0, i] = read05.parse(
                list(map(str, (*key, *fake.single(*key)))),
                key,
                s.header(True),
                self.plan,
            )
        read05.check_edges(block, True)
        block[0, 0]["w_projection"] *= -1
        with self.assertRaises(ValueError):
            read05.check_edges(block, True)
