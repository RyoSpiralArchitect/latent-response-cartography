"""Cross-check secondary paths without a checkpoint or output tables."""

import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan08 as a
import secondary08 as extra
import audit08 as audit
import effects08 as effects


class CrossChecks(unittest.TestCase):
    def test_signed_assignment(self):
        for style in a.STYLES:
            for i, f in itertools.product(a.GROUPS, a.FRAMES):
                base = (73000 if style == "fresh" else 72000) + i
                fr = a.p.design(base, f, range(100, 168), [1000, 1001, 27])
                for arm, m, o in a.r.LISTS:
                    correct = a.old.answer(fr, a.layout(style), (arm, m, o))
                    row = dict(
                        style=style,
                        plane=i,
                        frame=f,
                        arm=arm,
                        m=m,
                        o=o,
                        polarity=correct,
                    )
                    self.assertEqual(audit.polarity(row), correct)
        with self.assertRaises(ValueError):
            audit.polarity(dict(row, polarity=-correct))

    def test_complete_comparisons(self):
        by_name = {v.name: v for v in a.GRID}
        edges = list(extra.comparisons())
        self.assertEqual(len(edges), len(set(edges)))
        self.assertEqual(len(edges), 30)
        for change, fixed, start, end in edges:
            x, y = by_name[start], by_name[end]
            if change == "angle":
                self.assertEqual((x.scale, y.scale), (fixed, fixed))
                self.assertAlmostEqual(x.rho, y.rho)
                self.assertLess(x.h / x.m, y.h / y.m)
            else:
                self.assertEqual((x.ray, y.ray), (fixed, fixed))
                self.assertAlmostEqual(x.h / x.m, y.h / y.m)
                self.assertLess(x.rho, y.rho)

    def test_both_polar_paths(self):
        unordered = {frozenset((i, j)) for _, _, i, j in extra.comparisons()}
        for path in (
            ("B", "B_unit", "D"),
            ("B", "D_high", "D"),
            ("A", "A_low", "C"),
            ("A", "C_unit", "C"),
        ):
            for i, j in itertools.pairwise(path):
                self.assertIn(frozenset((i, j)), unordered)

    def test_weight_identity(self):
        for cells in itertools.product((0, 20, 32), repeat=4):
            expected = effects.contrasts(cells)
            for name, w in audit.WEIGHTS.items():
                self.assertEqual(
                    expected[name], sum(x * y for x, y in zip(cells, w, strict=True))
                )
