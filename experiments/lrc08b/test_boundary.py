"""Exercise missed excursions, branching refinement, paired metrics and alternatives."""

import io
import itertools
import math
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as q
import transitions as tr
import primary as p
from readings import traces
from transitions import Pair

LAB = q.Label(2, 0, "short", 0, 0, 1, 1, 1, 10, 20, 3, -1, 0, "-", 0, 0)
GOOD = Pair(2, -2, 10, 20, 0.02)
BAD = Pair(-1, 1, 20, 10, 0.03)
OTHER = Pair(1, -1, 30, 20, 0.02)


def sample(fn, deep=False):
    first = q.GUARD if deep else q.GRID
    obs = {k: fn(k) for k in first}
    cur = tr.changes(obs, first)
    while todo := tr.requested(cur):
        obs.update((k, fn(k)) for k in todo)
        cur = tr.descend(obs, cur)
    return obs


class Lattice(unittest.TestCase):
    def test_two_changes_in_one_cell(self):
        def fn(k):
            return BAD if k < 382 else GOOD if k >= 794 else OTHER

        obs = sample(fn)
        self.assertEqual(tr.verify_lattice(obs, False), [381, 793])
        del obs[512]
        with self.assertRaises(ValueError):
            tr.verify_lattice(obs, False)

    def test_same_ends_hidden(self):
        def fn(k):
            return GOOD if 446 <= k < 712 else BAD

        self.assertEqual(tr.verify_lattice(sample(fn), False), [])
        self.assertEqual(tr.verify_lattice(sample(fn, True), True), [445, 711])

    def test_tie_is_distinct(self):
        obs = sample(
            lambda k: OTHER if k < 512 else OTHER._replace(pos=0.0) if k == 512 else BAD
        )
        self.assertEqual(tr.verify_lattice(obs, False), [511, 512])
        self.assertFalse(p.hit(LAB, "arc", obs[512], False))

    def test_wrong_points(self):
        obs = sample(lambda k: GOOD)
        obs[300] = GOOD
        with self.assertRaises(ValueError):
            tr.verify_lattice(obs, False)
        with self.assertRaises(ValueError):
            tr.verify_lattice(obs, True)
        with self.assertRaises(ValueError):
            q.geometry("AB", -1)

    def test_sign_and_top(self):
        for v in (
            GOOD._replace(top_n=10),
            GOOD._replace(pos=math.nan),
            GOOD._replace(js=0.7),
            BAD._replace(top_n=-1),
        ):
            with self.assertRaises(ValueError):
                v.valid(10, 20)
        tiny = OTHER._replace(pos=1e-11)
        with self.assertRaises(ValueError):
            tiny.compare(tiny._replace(pos=-1e-11))
        with self.assertRaises(ValueError):
            GOOD.compare(GOOD._replace(js=0.021))
        self.assertTrue(p.hit(LAB, "arc", OTHER, False))
        self.assertFalse(p.hit(LAB, "arc", OTHER, True))
        self.assertTrue(p.hit(LAB, "split", BAD, True))

    def test_duplicate(self):
        header = ",".join(q.RAW) + "\n"
        row = "2,0,1.0,1.0,10,10,0\n"
        with self.assertRaisesRegex(ValueError, "trace width"):
            list(traces(io.StringIO(header + row + "\n" + row)))
        text = header + row * 2
        with self.assertRaisesRegex(ValueError, "sample order"):
            list(traces(io.StringIO(text)))


class Geometry(unittest.TestCase):
    def test_common_points(self):
        for k in range(0, q.LIMIT + 1, 19):
            m, h, _ = q.geometry("AB", k)
            v, y, _ = q.geometry("CD", k)
            w, x, _ = q.geometry("ray", k)
            self.assertEqual(h, y)
            self.assertEqual(v, w)
            self.assertAlmostEqual(math.atan2(h, m), math.atan2(x, w))
            self.assertAlmostEqual(math.hypot(*q.geometry("arc", k)[:2]), 1.0)
            self.assertEqual(q.geometry("aim", k), q.geometry("sham", k))
        self.assertEqual(q.geometry("AB", 0), q.geometry("arc", 0))
        self.assertEqual(q.geometry("BD", q.LIMIT), q.geometry("arc", q.LIMIT))

    def test_inputs(self):
        _, data, _, meta = q.manifest()
        labs = [lab for g in data.values() for lab in g]
        self.assertEqual(sum(lab.zero for lab in labs), 19 * 40)
        self.assertEqual(sum(lab.systematic for lab in labs), 288)
        self.assertEqual({lab.trial for lab in labs if lab.matched}, q.archive()[2])
        self.assertEqual(sum(q.full_index(*key) is not None for key in data), 12)
        self.assertEqual(meta["dense_extra_pairs"], 242816)
        for i in range(96):
            for lab, other in zip(data[i, "hold", 0], data[i, "hold", 1], strict=True):
                self.assertEqual(lab.split_sign, -other.split_sign)
                self.assertEqual(lab.polarity, lab.m * lab.o)
        self.assertLessEqual(
            2 * (meta["base_pairs"] + meta["dense_extra_pairs"] + q.MAX_ADD)
            + 4 * q.MAX_EDGES
            + 12240,
            q.MAX_Q,
        )


class Contrasts(unittest.TestCase):
    def common(self):
        return {key: {k: GOOD for k in q.GRID} for key in q.PATHS}

    def test_angular_or_distance_alignment(self):
        for key, z in (("CD", 1), ("ray", -1)):
            data = self.common()
            base = p.UNIT * z
            data[key] = dict.fromkeys(q.GRID, BAD)
            self.assertEqual(p.score(LAB, data), (base, base, 0, 0, 0, 0))
            data[key] = dict.fromkeys(q.GRID, OTHER)
            self.assertEqual(p.score(LAB, data), (0, base // 2, 0, 0, 0, 0))

    def test_approach(self):
        data = self.common()
        data["aim"][q.LIMIT // 4] = BAD
        data["sham"][3 * q.LIMIT // 4] = BAD
        self.assertEqual(p.score(LAB, data)[2:4], (p.UNIT * 2, p.UNIT * 2))
        data["sham"][3 * q.LIMIT // 4] = GOOD
        data["aim"][3 * q.LIMIT // 4] = OTHER
        self.assertEqual(p.score(LAB, data)[2:4], (p.UNIT, 0))

    def test_use(self):
        obs = self.common()
        obs["arc"][0] = BAD
        self.assertEqual(p.score(LAB, obs)[-2:], (128, 128))
        obs["turn"][0] = BAD
        obs["split"][0] = GOOD
        for k in q.GRID[1:]:
            obs["split"][k] = BAD
        self.assertEqual(p.score(LAB, obs)[-2:], (0, 0))

    def test_bootstrap(self):
        vals = [1 + i % 3 for i in range(96)]
        cols = [vals] * 18
        z, res = p.bootstrap(cols, 200)
        self.assertGreater(z, 0)
        self.assertAlmostEqual(res[0]["estimate"], 2 / p.DEN)
        self.assertAlmostEqual(res[0]["se"], math.sqrt(64) / (96 * p.DEN))
        self.assertEqual(set(p.decide(res).values()), {"positive"})
        for j, k in itertools.product((1, 2, -1), (-1, 0)):
            test = cols[:]
            test[j] = [v * k for v in vals]
            _, rows = p.bootstrap(test, 40)
            self.assertEqual(p.decide(rows)[p.KINDS[j][1].split("_")[0]], "withheld")
        _, allneg = p.bootstrap([[-v for v in vals]] * 18, 100)
        self.assertEqual(set(p.decide(allneg).values()), {"negative"})
