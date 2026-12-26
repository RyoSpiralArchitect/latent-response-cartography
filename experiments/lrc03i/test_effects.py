"""No model dependency. Recover an eight-state allocation by enumerating orders."""

import sys
import unittest
from collections import Counter
from itertools import permutations
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pairs
from pairs import gap, spans
import effects as e


class Positions(unittest.TestCase):
    def test_population(self):
        a, b = gap.manifest(), spans.manifest()
        self.assertEqual(pairs.coverage(a, b), pairs.INPUTS)
        self.assertEqual(pairs.PROMPTS + pairs.CONTROL, 49280)
        self.assertEqual(pairs.ROWS, 211200)
        for i, j in enumerate(pairs.PEERS):
            self.assertNotEqual(i, j)
            self.assertEqual(pairs.PEERS[j], i)

    def test_partition(self):
        for panel, d in zip((*pairs.PANELS, "before"), (1, 1, 1, 4, 0), strict=True):
            p = pairs.partition(panel)
            self.assertEqual(
                Counter(t for v in p.values() for t in v),
                Counter(range(6 if panel.startswith("pair") else 3)),
            )
            self.assertEqual(sum(t > p["K"][0] for t in p["G"]), d)
            self.assertEqual(p["T"][0] - p["K"][0], d + 1)

    def test_selection(self):
        self.assertIsNone(pairs.select("tail_fragment", "parallel_fresh_0_p_p"))
        self.assertIsNone(pairs.select("pair_fragment", "opposed_1x4_mixed_q_p"))
        self.assertIsNone(pairs.select("pair_fragment", "opposed_1x1_regular_p_p"))
        self.assertEqual(
            pairs.select("pair_fragment", "opposed_4x4_mixed_p_p"), "pair4"
        )


class Scores(unittest.TestCase):
    def test_both_assignments_and_orientations(self):
        v = (6, 4, 4, 6, 4, 6, 6, 4)
        self.assertEqual(e.response(v), (1, 1, 0))
        self.assertEqual(e.response(v[::-1]), (-1, 0, 1))
        self.assertEqual(e.response(tuple(-x for x in v)), (-1, 0, 1))
        self.assertEqual(e.response(v[:4] * 2), (0, 0, 0))
        self.assertEqual(e.response((6, 6, *v[2:])), (0.75, 0, 0))
        stats = e.intervention(v, [7] * 8, v, [7] * 8, 7, 9)
        self.assertEqual(
            (stats["four"], stats["top"], stats["hits"], stats["constant"]),
            (0, 0, 4, 1),
        )

    def test_intervention_failure(self):
        v = (1, -1, -1, 1, -1, 1, 1, -1)
        w = [5, 6, 6, 5, 6, 5, 5, 6]
        result = e.intervention(v, w, [-t for t in v], w, 5, 6)
        self.assertEqual(
            [result[k] for k in ("four", "top", "hits", "flipped", "changed")],
            [2, 2, 8, 8, 0],
        )
        with self.assertRaises(ValueError):
            e.intervention(v, [5] * 8, v, w, 5, 6)

    def test_shapley_against_all_orders(self):
        # Generic nonlinear scalar game indexed by the positions copied from A.
        v = [-3.5, 1.7, -9, 4.6, 6, 2.1, 8.5, 3.8]
        j = {"clean": v[7] - v[0]}
        for h, t in enumerate(pairs.POS):
            j[t] = v[7 ^ (1 << h)] - v[1 << h]
        phi = e.shapley(j)
        for h, t in enumerate(pairs.POS):
            margins = []
            for order in permutations(range(3)):
                c = sum(1 << p for p in order[: order.index(h)])
                margins.append(v[c | (1 << h)] - v[c])
            self.assertAlmostEqual(phi[t], mean(margins))
        self.assertAlmostEqual(sum(phi.values()), j["clean"])

    def test_gate_is_strict(self):
        conf = dict(fragment=dict(low=0.01), ascii=dict(low=0))
        self.assertEqual(e.decide(conf)["failed"], ["ascii"])
        conf["ascii"]["low"] = 1e-8
        self.assertTrue(e.decide(conf)["support"])

    def test_duplicate_control(self):
        record = dict(
            frame=0, kind="a", tag="b", panel="c", swap="d", max_abs_logit_error=0
        )
        expected = {"checks": {(0, "a", "b", "c", "d")}}
        for samples in ([], [record, record], [dict(record, max_abs_logit_error=0.01)]):
            with self.assertRaises(ValueError):
                e.check_records({"checks": samples}, expected)


if __name__ == "__main__":
    unittest.main()
