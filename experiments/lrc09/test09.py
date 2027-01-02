"""Protocol edge cases and deliberately broken rows. No network, model or scientific packages."""

import itertools
import math
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan09 as p
import rows09 as io
import select09 as sel
import audit_fits09 as fits
import audit_maps09 as a


class Lists(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = p.inventory()
        cls.panels = {stage: p.panel(cls.r, stage) for stage in p.STAGES}

    def test_schedule(self):
        meta = p.read(p.HERE / "roundtrip.json")
        self.assertEqual(p.schedule(self.r), meta["lists"])
        self.assertEqual(
            meta["round_trips"], sum(len(v) * 2 * 4117 for v in self.panels.values())
        )

    def test_all_roles_disjoint_across_stages(self):
        ids = [{w for f in v for w in f["lists"][0]} for v in self.panels.values()]
        self.assertEqual(ids[0] & ids[1], {27, 187})
        self.assertFalse((ids[0] | ids[1]) & set(self.r["candidates"]))
        for rows in self.panels.values():
            counts = Counter(w for f in rows for w in f["lists"][0][::4])
            self.assertEqual(Counter(counts.values()), {4: 384, 2: 768, 5: 300, 6: 6})

    def test_counterbalanced_orders(self):
        for rows in self.panels.values():

            def key(fr, h):
                cues = fr["lists"][0][24 * h : 24 * h + 24 : 4]
                return cues.index(fr["keys"][0]) < cues.index(fr["keys"][1])

            codes = [
                tuple(key(x, h) == key(y, h) for h in (0, 1))
                for x, y in zip(rows[::2], rows[1::2])
            ]
            for cells in (codes[:48], codes[::2], codes[1::2], codes):
                self.assertEqual(
                    Counter(cells),
                    dict.fromkeys(
                        itertools.product((True, False), repeat=2), len(cells) // 4
                    ),
                )

    def test_read_sign_from_tokens(self):
        f = p.design(self.r, 0, 1)
        self.assertTrue(p.first_is_x(f))
        f["lists"].reverse()
        self.assertFalse(p.first_is_x(f))
        p.check_frame(f)
        f["lists"][1][0] = f["keys"][0]
        with self.assertRaises(ValueError):
            p.check_frame(f)

    def test_inventory_drift(self):
        altered = p.inventory()
        altered["answers"].reverse()
        with self.assertRaises(ValueError):
            p.validate(altered)


class Rebuild(unittest.TestCase):
    def test_margin_and_alphabet(self):
        single = {
            0: (1, "ĠA", 0.10),
            1: (2, "Ġ", 1.0),
            2: (3, "b", 0.099999999999),
            3: (4, "aB", 0.11),
            4: (5, "Å", 2.0),
            5: (6, "a9", 1.0),
        }
        self.assertEqual(
            sel.eligibility(single),
            ([0, 3], dict(nonletters=3, under_margin=1, eligible=2)),
        )

    def test_control_tie_and_type(self):
        cos = [[[0.0] * 5 for _ in range(5)] for _ in range(3)]
        groups, skipped = sel.choose(
            [(0.1, 0, 1)], cos, [9, 9, 3, 2, 1], [True, True, False, True, True]
        )
        self.assertEqual((groups, skipped), ([[0, 1, 3, 4]], 0))

    def test_skip_not_spent(self):
        cos = [[[0.0] * 6 for _ in range(6)] for _ in range(3)]
        cos[0][1] = [0.0, 0.0, 0.04, 0.04, 0.04, 0.04]
        groups, n = sel.choose(
            [(0.1, 0, 1), (0.2, 2, 3)], cos, [7, 7, 8, 8, 4, 4], [True] * 6
        )
        self.assertEqual((groups, n), ([[2, 3, 0, 1]], 1))

    def test_cap_same_token(self):
        top = [9] * 18 + [8] * 18
        cos = [[[0.0] * 36 for _ in top] for _ in range(3)]
        pairs = [(0.02, i, i + 1) for i in range(0, 18, 2)]
        groups, n = sel.choose(pairs, cos, top, [False] * 36)
        self.assertEqual(len(groups), 8)
        self.assertEqual(len(set(sum(groups, []))), 32)

    def test_duplicate_truncated_and_trailing(self):
        expected = [(0, 2), (0, 3)]
        for rows in (expected[:1], expected + [(1, 0)], [expected[0]] * 2):
            with tempfile.TemporaryDirectory() as folder:
                with io.output(folder, io.SAME) as f:
                    for row in rows:
                        f.writerow([*row, 0.2])
                with self.assertRaises(ValueError):
                    list(io.checked(folder, io.SAME, expected))

    def test_bad_values(self):
        for v in (-1.0, math.inf, -math.inf, 0.694, math.nan):
            with self.assertRaises(ValueError):
                io.js(v)
        with self.assertRaises(ValueError):
            io.real(["nan"])
        with self.assertRaises(ValueError):
            fits.check(0.0, math.nan)

    def test_technical_limit_and_leader(self):
        ids = list(range(4))
        for delta, match in ((1.00001e-8, True), (1e-14, False)):
            with self.assertRaisesRegex(ValueError, "direct comparison"):
                io.technical(
                    None,
                    "confirm",
                    {},
                    ids,
                    [[192, 0, 0, 6, delta, match]],
                    4 * 192 * 6,
                )


class Scores(unittest.TestCase):
    def test_diagonal_and_ties(self):
        self.assertEqual(a.drawn([[90.0, 1.0], [1.0, 2.0]]), [[0.0, 0.0], [0.0, 0.0]])
        x = [[1.0, -1.0], [1.0, -1.0]]
        self.assertEqual(a.votes([[0.0, 0.0], [0.0, 0.0]], x), [[50.0, 50.0]])
        self.assertEqual(a.votes([[0.0, -1.0], [-1.0, 0.0]], x), [[100.0, 100.0]])

    def test_two_orientations(self):
        x = [[1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [1.0, -1.0]]
        self.assertEqual(a.held(x, 0, 1), [50.0, 100.0])
        self.assertEqual(a.agreement(x)[0][1], 75.0)
        self.assertEqual(a.same(x), [[100.0, 0.0], [0.0, 0.0]])

    def test_normal_equations(self):
        fits.orthogonal([1.0, -1.0], [1.0, 1.0])
        with self.assertRaises(ValueError):
            fits.orthogonal([1.0, -0.9], [1.0, 1.0])
        self.assertEqual(fits.solve([[0.0, 1.0], [2.0, 0.0]], [3.0, 8.0]), [4.0, 3.0])

    def test_two_way_interval(self):
        rows = [[0.0, 0.0, 0.0], [2.0, 2.0, 2.0]]
        self.assertEqual(a.interval(rows), a.interval(list(zip(*rows))))
        self.assertAlmostEqual(a.interval(rows)[2], 3.5758)
        self.assertEqual(a.interval([[8.0] * 3] * 3), [8.0] * 3)

    def test_gate_thresholds(self):
        half = [[[1.0, -1.0] * 4] * 2] * 192
        x = [v for pair in half for v in pair]
        for wins in (691, 692):
            trials = [(1 if i % 2 == 0 else -1) if i < wins else 0 for i in range(768)]
            own = [
                [trials[j : j + 2], trials[j + 2 : j + 4]]
                for j in range(0, len(trials), 4)
            ]
            f = SimpleNamespace(half=half, own=own)
            self.assertEqual(a.gate(f, x)["go on"], wins == 692)
            self.assertFalse(
                a.gate(f, [[t * (-1) ** k for t in row] for k, row in enumerate(x)])[
                    "go on"
                ]
            )

    def test_strict_boundaries(self):
        v = dict(
            map=[55, 54, 56], word=[1, 0.5, 2], near=[52, 51, 53], far=[49, 48, 50]
        )
        self.assertEqual(
            a.verdict(v, True),
            dict(map="undecided", word="undecided", near="not read", far="not read"),
        )
        v["map"] = [55, 54.0001, 56]
        self.assertEqual(a.verdict(v, True)["near"], "not found")
        self.assertEqual(a.verdict(v, True)["far"], "not found")
        v.update(word=[1, 0.50001, 1.9], near=[52, 51.0001, 53], far=[49, 48, 49.9999])
        self.assertEqual(
            a.verdict(v, True),
            dict(map="stays", word="mark", near="found", far="found"),
        )
        self.assertEqual(set(a.verdict(v, False).values()), {"undecided"})
        for high, expected in (
            (-0.501, "apart"),
            (-0.5, "no mark"),
            (1.999, "no mark"),
            (2.0, "undecided"),
        ):
            v["word"] = [-1.0, -2.0, high]
            self.assertEqual(a.verdict(v, True)["word"], expected)


if __name__ == "__main__":
    unittest.main()
