"""Check order, separation, suffix novelty and pairing from the displayed tokens."""

import hashlib
import random
import sys
import unittest
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spans
import distance as a
from spans import gap, base


class Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = spans.manifest()

    def test_inventory(self):
        frames = self.plan["frames"]
        self.assertEqual(len(frames), 44)
        words = {
            i for f in frames for key in ("keys", "fill", "spacers") for i in f[key]
        }
        self.assertEqual(len(words), 3080)
        prev = gap.manifest()
        for f in prev["frames"]:
            self.assertTrue(
                words.isdisjoint(
                    f["keys"] + f["fill"] + f["probe"] + f["word"] + f["gaps"]
                )
            )
        leads = {i for f in frames for i in f["fragment"]}
        self.assertEqual(len(leads), 88)
        self.assertTrue(
            leads.isdisjoint(i for f in prev["frames"] for i in f["fragment"])
        )
        self.assertEqual(len({t for f in frames for t in f["pair"]}), 44)
        self.assertEqual(len(spans.schedules()), 60)
        for k, f in enumerate(frames):
            self.assertNotIn(212, f["pair"])
            self.assertEqual(f["tail"], [212, f["pair"][1]])
            self.assertEqual(f["pair"], frames[k ^ 1]["pair"][::-1])
            seq = f["mixed"]
            self.assertEqual(sorted(seq), [0, 0, 1, 1, 2, 2, 3, 3])
            self.assertEqual((seq[0], seq[-1]), (0, 3))
            self.assertNotEqual(seq[:4], seq[4:])
            self.assertFalse(any(x == y for x, y in zip(seq, seq[1:])))

    def test_all_prompts(self):
        seen = set()
        for x, y, batch in spans.batches(self.plan):
            self.assertEqual(len(batch), 80)
            for i, ((k, kind, arm, m, o, label), seq) in enumerate(batch):
                f = self.plan["frames"][k]
                task, mode, schedule, first, test = arm.split("_")
                d, q = map(int, mode.split("x"))
                self.assertEqual(len(seq), 86)
                seen.add(hashlib.sha256(" ".join(map(str, seq)).encode()).digest())
                self.assertEqual(seq[:-1], batch[(i + 40) % 80][1][:-1])
                self.assertEqual(seq[:80], batch[(i % 40) // 10 * 10][1][:80])
                t = f[kind.split("_")[1]]
                self.assertEqual(seq[-1], t[int(test == "q")])
                self.assertEqual(seq[84 - q], f["keys"][base.QUERIES.index(label)])
                self.assertEqual(seq[80 : 84 - q] + seq[85 - q : 85], f["spacers"][-4:])
                if i % 10:
                    continue
                count = sum(tuple(seq[-2:]) == v for v in zip(seq[:79], seq[1:80]))
                self.assertEqual(count, 2 if d == q == 0 else 0)
                self.assertEqual(seq[4 - d], f["keys"][int(o < 0)])
                self.assertEqual(seq[5], t[int(first == "q")])
                self.assertEqual(
                    [v for j, v in enumerate(seq[:80]) if j % 10 >= 7], f["fill"]
                )
                slots = []
                for j in range(0, 80, 10):
                    self.assertEqual(
                        seq[j : j + 4 - d] + seq[j + 5 - d : j + 5],
                        f["spacers"][j // 10 * 4 : j // 10 * 4 + 4],
                    )
                    key, tok, answer = seq[j + 4 - d], seq[j + 5], seq[j + 6]
                    want_x = (key == f["keys"][0]) == (m == 1)
                    if tok == t[1]:
                        want_x = not want_x
                    self.assertEqual(answer, x if want_x else y)
                    slots.append((key, tok))
                self.assertEqual(
                    sorted(slots), sorted(list(product(f["keys"][:2], t)) * 2)
                )
                self.assertEqual(slots[:4] == slots[4:], schedule == "regular")


class Contrasts(unittest.TestCase):
    def test_additive_distance(self):
        r = a.contrast({(d, q): 2 * d - 3 * q + 7 for d, q in a.GAPS})
        self.assertEqual(
            (r["demo"], r["query"], r["both"], r["interaction"], r["matched"]),
            (2, -3, -1, 0, 0),
        )

    def test_exact_suffix(self):
        r = a.contrast({g: float(g == (0, 0)) for g in a.GAPS})
        self.assertEqual((r["matched"], r["both"], r["interaction"]), (0, -1, 1))
        r = a.contrast({(d, q): int(d == q) for d, q in a.GAPS})
        self.assertEqual((r["matched"], r["both"], r["interaction"]), (1, 0, 2))

    def test_pair_bootstrap(self):
        g = random.Random(2213)
        draws = [g.choices(range(22), k=22) for _ in range(20000)]
        r = a.interval([1, -1] * 22, draws)
        self.assertEqual(
            (r["estimate"], r["low"], r["high"], r["positive"]), (0, 0, 0, 0)
        )

    def test_flipped_counts(self):
        rows = []
        for t, m, o in product("pq", (1, -1), (1, -1)):
            data = dict(
                family="pair_fragment", order="mixed", k=0, d=4, q=4, first=t, m=m, o=o
            )
            data.update({field: 0 for field in a.CELLS})
            data.update(
                s=1,
                control=0,
                js=0,
                J=1,
                ordered=int(t == "p" or m == 1),
                D_mask=(5 if m == 1 else 3),
            )
            rows.append(data)
        r = a.frame(rows)
        self.assertEqual((r["ordered"], r["joint"], r["joint_D"]), (6, 2, 4))
        self.assertEqual(r["joint_minus_D"], 0.25)


if __name__ == "__main__":
    unittest.main()
