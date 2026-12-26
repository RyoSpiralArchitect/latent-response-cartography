"""Synthetic eligibility, order, gate and precommit regression tests. No weights."""

import sys
import unittest
from collections import Counter
from itertools import permutations
from pathlib import Path
from random import Random

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_projection as plan
import score_projection as score
from plan_projection import w


class Project(unittest.TestCase):
    def test_assignment(self):
        # The two nearest neighbours can be the same word. Compare to exhaustive search.
        rng = Random(601)
        for _ in range(100):
            vals = [
                (j, rng.randrange(9), rng.randrange(9), rng.randrange(9))
                for j in range(11)
            ]
            rng.shuffle(vals)
            for name, a, b, x in plan.best(vals):
                options = [
                    (v[0], z[0], v[1] - z[1] if name == "projection" else v[2] + z[3])
                    for v, z in permutations(vals, 2)
                ]
                self.assertEqual(
                    (a, b, x), min(options, key=lambda row: (-row[-1], *row[:2]))
                )
        self.assertEqual(
            plan.best([(n, 0, 0.1, 0.4) for n in (35, 18, 42)]),
            [("projection", 18, 35, 0), ("neighbor", 18, 35, 0.5)],
        )

    def test_eligibility(self):
        obj = w.manifest()
        seen = {
            w.LINE,
            27,
            5204,
            426,
            3736,
            *obj["keys"],
            *obj["decoys"],
            *obj["answers"],
        }
        ids = [j for j in range(2, 50277) if j not in seen][: plan.CANDIDATES]
        plan.validate(ids, obj)
        for item in (
            ids[1],
            w.LINE,
            obj["keys"][0],
            obj["decoys"][27],
            obj["answers"][-1],
        ):
            with self.assertRaises((ValueError, AssertionError)):
                plan.validate(sorted([*ids[1:], item]), obj)
        maps = {(i, k): ids[:16] for i in w.TEST for k in plan.METHODS}
        original = w.design(obj, w.TEST[0])
        maps[w.TEST[0], "projection"] = [
            original["keys"][2 * original["target"]],
            *ids[1:16],
        ]
        with self.assertRaisesRegex((ValueError, AssertionError), "key exposure"):
            plan.template_hash(obj, maps, "colon")

    def test_order_and_tie(self):
        # A tie loses in both orientations. A wrong leader can also be neither X nor Y.
        direct = score.s.matches((0, -1, 50, 12), 1, 1, 39, 12)
        backward = score.s.matches((0, -1, 50, 12), -1, 1, 39, 12)
        self.assertEqual(
            (direct["binary"], backward["binary"], direct["both"], direct["reverse"]),
            (1, 0, 0, 0),
        )
        self.assertEqual(direct["rank"], 1)
        self.assertEqual(direct["top"], 1)
        self.assertEqual(backward["top"], direct["reversed_top"])

    def test_required_controls(self):
        rows = {
            (i, m, a): Counter()
            for i in w.TEST
            for m in score.RUNNERS
            for a in ("map", "split")
        }
        for i in w.TEST:
            rows[i, "near", "map"] = Counter(binary=24, rank=15, top=10, top_both=4)

        def gates(recovered=True):
            obj = score.decision(rows, recovered, draws=40)
            return tuple(obj[m]["supported"] for m in score.METRICS)

        self.assertEqual(gates(False), (False,) * 3)
        self.assertEqual(gates(), (True,) * 3)
        for i in w.TEST:
            rows[i, "shifted", "map"]["rank"] = 15
        self.assertEqual(gates(), (True, True, False))
        for i in w.TEST:
            rows[i, "near", "map"]["top_reverse"] = 4
        self.assertEqual(gates(), (True, False, False))
        for i in w.TEST:
            rows[i, "near", "map"]["binary"] = 16
        self.assertEqual(gates(), (False,) * 3)


if __name__ == "__main__":
    unittest.main()
