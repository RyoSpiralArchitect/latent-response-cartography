"""CPU-only checks requiring no model, tokenizer or external packages."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heads
import contrast as c


class HeadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layouts = heads.plans()

    def test_population(self):
        self.assertEqual(heads.inputs(self.layouts), heads.INPUTS)
        self.assertEqual(sum(heads.SIZE.values()), 42240)

    def test_pairing(self):
        for panel in heads.PANELS:
            peers = heads.peer(panel)
            self.assertEqual(sorted(peers), list(range(10)))
            for i, j in enumerate(peers):
                self.assertEqual(peers[j], i)
                self.assertNotEqual(i, j)
            self.assertEqual(peers[:2], (1, 0))
        self.assertEqual(heads.peer("four_keys")[2:4], (3, 2))

    def test_example_answers_and_reversal(self):
        # Infer each answer without using state bits or the scorer's signs.
        for panel in heads.PANELS:
            for x, y, rows in heads.batches(panel, self.layouts[panel]):
                lo = []
                for i, (_, seq) in enumerate(rows):
                    key = seq[80 + heads.key_index(panel)]
                    found = [
                        seq[j + 6]
                        for j in range(0, 80, 10)
                        if key in seq[j : j + 5] and seq[j + 5] == seq[-1]
                    ]
                    active = i % 10 < (4 if panel == "four_keys" else 2)
                    if active:
                        self.assertEqual(len(found), 1 if panel == "four_keys" else 2)
                        self.assertEqual(len(set(found)), 1)
                        self.assertIn(found[0], (x, y))
                        lo.append(1 if found[0] == x else -1)
                    else:
                        self.assertFalse(found)
                        lo.append(0)
                flipped = [
                    lo[i - i % 10 + heads.peer(panel)[i % 10]] for i in range(80)
                ]
                w = c.index(panel, rows)
                self.assertEqual(c.signed(w, lo), 1)
                self.assertEqual(c.signed(w, flipped), -1)
                self.assertEqual(c.signed(w, [1] * 80), 0)

    def test_unrelated_pairs(self):
        for panel in heads.PANELS:
            _, _, rows = next(heads.batches(panel, self.layouts[panel]))
            weights = c.index(panel, rows)
            signs = []
            for i, (ident, seq) in enumerate(rows):
                s = 1 if i < 40 else -1
                signs.append(
                    0 if i % 10 < 2 else s * ident[3] * (1 if i % 10 < 6 else -1)
                )
            if panel == "four_keys":
                signs = [0 if i % 10 < 4 else v for i, v in enumerate(signs)]
            self.assertEqual(
                c.signed(weights, signs), 0 if panel == "four_keys" else -1
            )

    def test_development_selection(self):
        one = dict.fromkeys(heads.NAMES, 1.0)
        one.update(clean=1.0, h3=-1.0, h5=-1.0)
        chosen = c.select([one] * 88)
        self.assertEqual(chosen["selected"], 3)
        self.assertEqual(chosen["effects"]["h3"], 1.0)
        one["h3"] = 2.0
        self.assertEqual(c.select([one] * 88)["selected"], 5)

    def test_effect_and_complement(self):
        j = dict(clean=2.0, all=-2.0, h4=-1.0, rest=1.0)
        self.assertEqual(list(c.criteria(j, 4).values()), [2.0, 1.0, 0.5, 1.0])
        j["rest"] = -1.5
        self.assertLess(c.criteria(j, 4)["selected_minus_rest"], 0)
        self.assertEqual(c.effect(2.0, 2.0), 0)
        self.assertEqual(c.effect(2.0, -2.0), 2.0)

    def test_every_bound_strict(self):
        stats = {k: dict(low=1.0) for k in c.CRITERIA}
        self.assertTrue(c.decide(7, stats)["support"])
        for k in c.CRITERIA:
            result = c.decide(7, dict(stats, **{k: dict(low=0.0)}))
            self.assertFalse(result["support"])
            self.assertEqual(result["failed"], [k])


if __name__ == "__main__":
    unittest.main()
