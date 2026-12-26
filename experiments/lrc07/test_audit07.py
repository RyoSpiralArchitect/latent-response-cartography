import itertools
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "words"))
import audit07 as check
import outer07 as extra
import plan_words as w
import score_words as s


class CounterCheck(unittest.TestCase):
    def test_group_assignments(self):
        obj = w.manifest()
        for start in range(0, 128, 16):
            seen = set()
            for i in range(start, start + 16):
                plan = w.design(obj, i)
                j, flip, foil = check.assignment(i)
                self.assertEqual(
                    (j, flip, foil), (plan["target"], plan["flip"], plan["foil"])
                )
                self.assertNotEqual(j, foil)
                seen.add((j, flip))
            self.assertEqual(len(seen), 16)

    def test_binary_and_free_choices(self):
        for pos, neg, u, v, sign, order in itertools.product(
            (0.4, 0, -0.8), (0.2, 0, -0.5), (1, 2, 3), (1, 2, 3), (1, -1), (1, -1)
        ):
            a = check.count(pos, neg, u, v, 1, 2, sign, order)
            b = s.matches((pos, neg, u, v), order, sign, 1, 2)
            for x, y in (
                ("hit", "rank"),
                ("binary", "binary"),
                ("both", "both"),
                ("reverse", "reverse"),
                ("leader", "top"),
                ("both_top", "top_both"),
                ("top_reverse", "top_reverse"),
                ("reversed_top", "reversed_top"),
            ):
                self.assertEqual(a[x], b[y])
            if not a["binary_tie"]:
                self.assertEqual(a["binary"], 1 + a["both"] - a["reverse"])
                self.assertEqual(a["silent"], b["same"])

    def test_group_zero_fallback(self):
        x = check.count(3, 3, 200, 200, 200, 100, 1, -1)
        self.assertEqual(
            [x[k] for k in ("tie", "hit", "silent", "leader", "binary", "both_top")],
            [1, 0, 1, 1, 1, 0],
        )

    def test_split_orientation(self):
        obj = w.manifest()
        for i in w.TEST:
            plan = w.design(obj, i)
            signs = [extra.nominal(i, f) for f in range(4, 8)]
            self.assertEqual(
                signs, [frame["split_sign"] for frame in plan["frames"][4:]]
            )
            self.assertEqual(sum(signs), 0)

    def test_overlap(self):
        self.assertEqual(extra.trigrams(["Apple", "Ban"]), {"app", "ppl", "ple", "ban"})
        self.assertEqual(extra.trigrams(["Ba", "n", ""]), set())
        self.assertEqual(
            extra.trigrams(["Apple"]) & extra.trigrams(["apply"]), {"app", "ppl"}
        )
