"""Synthetic orientation, exchange, ties and nuisance checks."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import single as s


def make(m, n, opposed):
    table = {}
    for t, sign in (("p", 1), ("q", -1 if opposed else 1)):
        for k, r in zip("abcd", (m, -m, n, -n), strict=True):
            table[t, k] = s.observations(sign * r, 4 if sign * r > 0 else 5, 4, 5)
    return table


class Single(unittest.TestCase):
    def test_one_list(self):
        for opposed in (True, False):
            table = make(-1, 1, opposed)
            for view in range(3):
                self.assertEqual(s.predict(table, opposed, view), (-1, 1))
                self.assertEqual(s.predict(table, not opposed, view), (0, 0))

    def test_every_answer_can_stay_the_same(self):
        table = make(1, -1, True)
        shifted = {k: s.observations(v[0] + 7, 4, 4, 5) for k, v in table.items()}
        self.assertEqual(s.predict(shifted, True, 0), (1, -1))
        self.assertEqual(s.predict(shifted, True, 1), (0, 0))
        self.assertEqual(s.predict(shifted, True, 2), (0, 0))

    def test_unsigned_is_invariant(self):
        a, b = make(1, 1, True), make(-1, 1, True)
        self.assertGreater(s.change(a, b), 0)
        self.assertEqual(s.change(a, b), s.change(b, a))
        self.assertEqual(s.predict(a, True, 0)[0], -s.predict(b, True, 0)[0])
        self.assertEqual(
            s.change(a, b), s.change(make(-1, -1, True), make(1, -1, True))
        )
        self.assertEqual(s.change(a, make(1, -1, True)), -s.change(a, b))

    def test_balanced_assignments(self):
        labels = [s.answers((a, b)) for a in range(4) for b in range(4)]
        self.assertEqual(len(set(labels)), 4)
        self.assertTrue(all(labels.count(x) == 4 for x in set(labels)))
        self.assertEqual(s.credit(0) ** 2, 0.25)
        self.assertEqual(s.observations(0, 7, 4, 5), (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
