"""Exercise trace accounting without importing the trained model."""

import csv
import io
from pathlib import Path
import sys
import unittest
from collections import Counter, defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit
import describe as d
import plan as q
import primary as p
from transitions import Pair
from test_boundary import LAB, GOOD, BAD, OTHER, sample


class Episodes(unittest.TestCase):
    def test_return_and_late(self):
        steps = {0: BAD, 1: OTHER, 2: BAD, 3: GOOD, 4: OTHER, q.LIMIT: OTHER}
        a = d.sequence(LAB, "arc", steps, [0, 1, 2, 3], False)
        b = d.sequence(LAB, "arc", steps, [0, 1, 2, 3], True)
        self.assertEqual((a["status"], b["status"]), ("0101", "010"))
        self.assertEqual(d.episodes(a)["returns"], 1)
        self.assertEqual(d.episodes(b)["same_ends_changed_inside"], 1)
        self.assertEqual(d.episodes(b)["missed_by_end"], 1)
        self.assertEqual(d.lag(a, b), "later_episode")

    def test_delays(self):
        def seq(first, exit_tick=-1):
            return dict(first=first, first_exit=exit_tick)

        for i, j, expected in [
            (-1, -1, "neither"),
            (31, -1, "binary_only"),
            (1, 1, "same_later"),
            (0, 0, "same_at_start"),
            (0, 24, "within_episode"),
        ]:
            self.assertEqual(d.lag(seq(i), seq(j)), expected)
        with self.assertRaises(ValueError):
            d.lag(seq(3), seq(1))
        with self.assertRaises(ValueError):
            d.lag(seq(-1), seq(3))

    def test_bias_and_difference(self):
        for g, b, g1, b1, expect in [
            (1, 3, 4, 2, "difference"),
            (1, 3, 1, 0.5, "bias"),
            (1, 3, 2, 1.5, "together"),
            (1, 3, 4, 0.5, "either"),
        ]:

            def to_pair(a, x):
                return Pair(a + x, x - a, 30, 30, 0.1)

            rec = {0: to_pair(g, b), 100: to_pair(g1, b1)}
            self.assertEqual(
                d.parts(LAB, "arc", rec, dict(first=100)), (expect, g1 - g, b - b1)
            )

    def test_missed_intervals(self):
        z = sample(lambda k: BAD if k < 256 or k >= 601 else GOOD, True)
        stats = defaultdict(Counter)
        d.density(LAB._replace(systematic=1), "arc", z, [255, 600], stats)
        self.assertEqual(stats["short", "arc", "systematic", "both_top"]["extra"], 2)
        self.assertEqual(stats["short", "arc", "systematic", "state"]["refined64"], 0)

    def test_margin_checks(self):
        self.assertEqual(
            d.validate_detail((2.0, 10, 20, 2.0, 35, 3.0), 0, LAB, GOOD), 0
        )
        self.assertEqual(
            d.validate_detail((1.0, 30, 10, 0.5, 30, -0.5), 0, LAB, OTHER), 0
        )
        for malformed in (
            (2.0, 10, 10, 1.0, 35, 3.0),
            (2.0, 10, 20, 2.0, 10, 3.0),
            (2.0, 10, 20, 2.0, 35, 0.1),
            (2.0, 10, 20, 2.0, 35, -0.1),
        ):
            with self.assertRaises(ValueError):
                d.validate_detail(malformed, 0, LAB, GOOD)

    def test_outside_winner(self):
        obs = {0: OTHER, 1: OTHER._replace(pos=-1.0), 2: Pair(-0.5, -1.0, 20, 20, 0.02)}
        detail = {
            (0, "arc", k): [
                (0.0, (obs[k][j], 0, 0, 1.0), (obs[k + 1][j], 0, 0, 1.0))
                for j in (0, 1)
            ]
            for k in (0, 1)
        }
        output = io.StringIO()
        stats = d.switch_stats()
        a = d.events(LAB, "arc", obs, [0, 1], detail, csv.writer(output), stats)
        self.assertEqual(a, [[0], []])
        self.assertEqual(len(output.getvalue().splitlines()), 2)
        self.assertEqual(stats[0]["hidden_binary"], 1)
        self.assertEqual(stats[0]["from_other"], 1)

    def test_secant(self):
        ct = Counter()
        diffs = []
        d.secants({0: BAD, q.LIMIT: GOOD}, [[21845], [200, 1000, 65535]], (ct, diffs))
        self.assertEqual((ct["moves"], ct["multiple"], ct["within5"]), (2, 1, 1))
        self.assertLess(diffs[0], 0.00001)


class IndependentAudit(unittest.TestCase):
    def test_recursion(self):
        obs = sample(lambda k: GOOD if k < 555 else BAD)

        def values():
            return [[1, k, *obs[k]] for k in sorted(obs)]

        _, edges, bits = audit.recover(values(), 10, 20, (10, 20), 1024)
        self.assertEqual(edges, [554])
        self.assertEqual(bits[0], ("10", 0, 555))
        obs[99] = GOOD
        with self.assertRaises(ValueError):
            audit.recover(values(), 10, 20, (10, 20), 1024)

    def test_contrasts(self):
        obs = {
            path: {k: (GOOD, BAD, OTHER)[(k // 1024 + j * j) % 3] for k in q.GRID}
            for j, path in enumerate(q.PATHS)
        }
        label = {k: str(v) for k, v in LAB._asdict().items()}
        tokens = {
            path: {
                k: tuple(10 if x > 0 else 20 for x in v[:2]) + v[2:4]
                for k, v in o.items()
            }
            for path, o in obs.items()
        }
        self.assertEqual(audit.contrast(label, tokens), list(p.score(LAB, obs)))

    def test_interval_replay(self):
        a = {
            (i, s): [(i * (j + 1) + f) % 22 - 10 for j in range(6)]
            for i in range(96)
            for f, s in enumerate(q.STYLES)
        }
        cols = [
            [a[i, s][j] * (16 // (4 * q.FRAMES[s])) for i in range(96)]
            for s in q.STYLES
            for j in range(6)
        ]
        z, expected = audit.intervals(a, draws=240)
        b, result = p.bootstrap(cols, draws=240)
        self.assertAlmostEqual(z, b, places=13)
        for row in result:
            for k, val in zip(
                ("estimate", "se", "ci_low", "ci_high", "sim_low", "sim_high"),
                expected[row["style"], row["contrast"]],
                strict=True,
            ):
                self.assertAlmostEqual(row[k], val, places=13)
