"""Synthetic regression cases; no framework, network or weight download."""

import json
import unittest

from archive import contrast, gate, summarize
from design import HERE, panels
from panel_analysis import CELLS, cell, factorial


class Archive(unittest.TestCase):
    def test_background_does_not_change_difference(self):
        clean = contrast(4, -4, 0, -3)
        offset = contrast(-672, -680, -676, -679)
        for k in ("sep", "S", "mid_D", "A_D", "B_D", "difference", "relative"):
            self.assertEqual(clean[k], offset[k])
        self.assertTrue(clean["raw"] and offset["extreme"] and offset["both_negative"])
        self.assertFalse(offset["raw_flip"])
        self.assertTrue(offset["relative_flip"])

    def test_unrelated_token_can_destroy_success(self):
        a = contrast(2, -2, 5, -2)
        self.assertTrue(a["raw"])
        self.assertFalse(a["relative"])
        self.assertEqual(summarize([a])["loss"], 1)

    def test_cutoffs(self):
        self.assertTrue(contrast(1, -1, 0, 0)["raw"])
        self.assertFalse(contrast(1, -1, 0, 0.1)["difference"])
        self.assertFalse(contrast(0, -2, 0, -1)["raw_flip"])
        self.assertTrue(contrast(-1, 1, 0, 1)["wrong_flip"])
        self.assertFalse(contrast(101, 99, 0, 99)["extreme"])
        with self.assertRaises(ValueError):
            contrast(1, 2, float("nan"), 0)

    def test_mediation_before_S(self):
        rows = [dict(pair=i, **contrast(5, -5, 0, 1 if i % 2 else 5)) for i in range(8)]
        g = gate("C1", rows, "difference")
        self.assertEqual(g["eligible"], 4)
        self.assertEqual(g["mediation_n"], 8)
        self.assertAlmostEqual(g["mu"], 0.2)
        self.assertFalse(g["passed"])
        self.assertTrue(gate("K3", rows, "difference")["passed"])
        self.assertFalse(gate("K3", [], "relative")["passed"])

    def test_pair_coverage(self):
        rows = [dict(pair=0, **contrast(2, -2, 0, -2)) for _ in range(5)]
        self.assertEqual(gate("K2", rows, "raw")["pairs_ge5"], 1)
        self.assertEqual(gate("K2", rows[:4], "raw")["pairs_ge5"], 0)


class Panel(unittest.TestCase):
    def test_probe_separation(self):
        plan = json.loads((HERE / "panel.json").read_text())
        fields = ["a", "b", "x", "y", "d", "fill", "neutral"]
        seen = set(plan["legacy"])
        for kind, i, r in panels(plan):
            if kind in ("primary", "reference"):
                ids = {
                    t
                    for k in fields
                    for t in (r[k] if isinstance(r[k], list) else [r[k]])
                }
                self.assertEqual(len(ids), 28)
                self.assertTrue(seen.isdisjoint(ids))
                seen.update(ids)
            else:
                old = plan["blocks"][128 + i]
                changes = {k for k in fields if r[k] != old[k]}
                self.assertEqual(
                    changes,
                    {
                        "x_only": {"x"},
                        "y_only": {"y"},
                        "xy_only": {"x", "y"},
                        "f_only": {"fill"},
                    }[kind],
                )

    def test_independent_offset_each_cell(self):
        cells = []
        for m, o in CELLS:
            offset = 200 * m - 5 * o + 3 * m * o
            cells.append(cell(offset + 3, offset - 3, [offset] * 8, m, o))
        b = factorial(cells, 0, 3)
        self.assertEqual(b["key"], 3)
        self.assertEqual(b["adjusted"], 0)
        self.assertEqual(sum(r["relative"] for r in cells), 2)
        self.assertEqual(sum(r["raw"] for r in cells), 0)

    def test_factor_recovery(self):
        cells = []
        for m, o in CELLS:
            d = -676 + 2 * m + 3 * o + 7 * m * o
            cells.append(cell(d + 1 + 5 * m, d - 1 - 5 * m, [d] * 8, m, o))
        b = factorial(cells, -670, 1)
        for k, v in dict(
            c=-676, mapping=2, order=3, x_first=7, exposure=-6, T=5, T0=0, key=1
        ).items():
            self.assertEqual(b[k], v)
        self.assertTrue(all(not r["raw"] and r["relative"] for r in cells))

    def test_sham_alignment_and_missing_cell(self):
        cells = [
            cell(4 * m, -4 * m, [4 * m] * 4 + [-4 * m] * 4, m, o) for m, o in CELLS
        ]
        self.assertEqual(factorial(cells, 0, 0)["adjusted"], 0)
        with self.assertRaises(ValueError):
            factorial(cells[:-1], 0, 0)

    def test_bias_only_and_ties(self):
        cells = [cell(8, 8, [8] * 8, m, o) for m, o in CELLS]
        self.assertEqual(factorial(cells, 8, 0)["T"], 0)
        self.assertFalse(any(r["relative"] for r in cells))
        self.assertEqual(cell(-1, 1, [0] * 8, -1, 1)["strong"], 1)
