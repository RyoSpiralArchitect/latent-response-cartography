"""Try to break the counterbalancing and sampling claims without a model."""

import itertools
import math
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan05 as p


class Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = p.manifest()

    def test_square(self):
        def vector(i):
            x, y = p.POINTS[i]
            return (
                (2**-0.5, x / 2, y / 2)
                if i < 4
                else (2**-0.5, x * 2**-0.5, y * 2**-0.5)
            )

        for i in range(8):
            self.assertAlmostEqual(math.hypot(*vector(i)), 1)
        self.assertEqual(len(set(p.EDGES)), 4)
        for a, i, j in p.EDGES:
            self.assertEqual(p.peer(j, a), i)
            self.assertAlmostEqual(math.dist(vector(i), vector(j)), 1)
            self.assertEqual(p.side(i, a), -p.side(j, a))
            mid = p.midpoint(i, a)
            self.assertEqual(mid, p.midpoint(j, a))
            self.assertEqual(p.side(mid, a), 0)
            self.assertAlmostEqual(
                math.dist(vector(i), vector(mid)), math.dist(vector(j), vector(mid))
            )

    def test_cues_and_answers(self):
        for _, _, frame in p.frames(self.plan):
            x, y, mark = frame["names"]
            for a, mode, m, o in p.LOGICAL:
                stem = p.templates(frame, a, mode, m, o)
                self.assertEqual(stem, p.templates(frame, *p.physical(a, mode, m, o)))
                self.assertEqual(stem[4::8], [mark] * 12)
                self.assertEqual(Counter(stem[5::8]), {x: 6, y: 6})
                for k, xy in enumerate(p.ANCHORS):
                    actual = [
                        stem[i + 3] for i in range(2, len(stem), 8) if stem[i] == -5 - k
                    ]
                    s = xy[p.AXES.index(a)]
                    if mode == "flat":
                        expected = [x if m * (1 if s else -1) > 0 else y] * 2
                    elif s and mode == "map":
                        expected = [x if s * m * o > 0 else y] * 2
                    else:
                        expected = [x, y]
                    self.assertEqual(sorted(actual), sorted(expected))
                if mode == "map":
                    other = p.templates(frame, "w" if a == "u" else "u", mode, m, o)
                    self.assertTrue(
                        all(
                            b == c or pos % 8 == 5
                            for pos, (b, c) in enumerate(zip(stem, other, strict=True))
                        )
                    )
                    split = p.templates(frame, a, "split", m, o)
                    self.assertEqual(split[5::8], stem[5::8])
                    self.assertEqual(
                        sum(b != c for b, c in zip(stem, split, strict=True)), 2
                    )
            for q, v in itertools.product(p.GAPS, range(8)):
                tail = p.suffix(frame, q, v)
                self.assertEqual(len(tail), 6)
                self.assertEqual(tail[-1], mark)
                self.assertEqual(tail[-q - 2], -v - 1)

    def test_bookends(self):
        for i, base in itertools.product(range(p.N), (0, 4)):
            batch = [p.frame(self.plan, i, base + j) for j in range(4)]
            self.assertEqual(
                {(f["book"][0], f["book"][-1]) for f in batch},
                set(itertools.product(p.SIGNS, repeat=2)),
            )
            self.assertEqual(sum(f["split_sign"] for f in batch), 0)
            for mode in p.ARMS:
                for a in p.AXES:
                    matches = 0
                    for fr in batch:
                        stem = p.templates(fr, a, mode, 1, 1)
                        keys = [z for z in stem[2::8] if z < 0 and p.side(-z - 1, a)]
                        matches += int(keys[0] == keys[-1])
                    self.assertEqual(matches, 2)

    def test_budget(self):
        self.assertEqual(p.READS, 245760)
        self.assertEqual(len(set(p.LISTS)), 20)
        self.assertEqual(len(self.plan["frames"]), 768)
        self.assertEqual(
            len({t for f in self.plan["frames"] for t in f["names"]}), 2304
        )
        self.assertEqual(len(p.XTRA), 14)
