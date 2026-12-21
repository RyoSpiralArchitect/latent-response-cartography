"""Layout, specificity, matched offsets, silent decisions and scoring controls."""

import hashlib
import sys
import unittest
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matched as p
import assess


class Design(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = p.manifest()

    def test_inventory(self):
        src = p.spans.manifest()["frames"]
        self.assertEqual(len(p.catalog()), 1424)
        self.assertEqual(len({tuple(f["draw"]) for f in self.plan["frames"]}), 44)
        words = {
            i
            for f in self.plan["frames"]
            for z in ("keys", "fill", "spacers")
            for i in f[z]
        }
        self.assertEqual(len(words), 3080)
        for group in (src, p.gap.manifest()["frames"]):
            self.assertTrue(
                words.isdisjoint(
                    i
                    for f in group
                    for z in ("keys", "fill", "spacers", "probe", "word", "gaps")
                    for i in f.get(z, [])
                )
            )
        for f, earlier in zip(self.plan["frames"], src, strict=True):
            self.assertNotIn(212, f["pair"])
            for name in ("pair", "fragment"):
                self.assertEqual(f[name], earlier[name])

    def test_actual_ids(self):
        seen = set()
        combos = {}
        for x, y, rows in p.batches(self.plan):
            for i, ((k, task, tag, ab, cd, name), seq) in enumerate(rows):
                seen.add(hashlib.sha256(" ".join(map(str, seq)).encode()).digest())
                f = self.plan["frames"][k]
                self.assertEqual(len(seq), 86)
                d = int(tag[0])
                self.assertEqual(seq[-1], f["fragment"]["pq".index(tag[-1])])
                self.assertEqual(seq[84 - d], f["keys"][p.QUERIES.index(name)])
                self.assertEqual(seq[80 : 84 - d] + seq[85 - d : 85], f["spacers"][-4:])
                self.assertEqual(rows[(i + 40) % 80][1][:-1], seq[:-1])
                self.assertEqual(seq[:80], rows[(i % 40) // 10 * 10][1][:80])
                count = sum(z == tuple(seq[-2:]) for z in zip(seq[:79], seq[1:80]))
                self.assertEqual(count, int(d == 0 and i % 10 < 4))
                if i % 10 or i >= 40:
                    continue
                combos[ab, cd] = seq
                examples = {}
                for j in range(8):
                    demo = seq[10 * j : 10 * j + 10]
                    key = f["keys"].index(demo[4 - d])
                    self.assertLess(key, 4)
                    t = f["fragment"].index(demo[5])
                    self.assertEqual(demo[7:], f["fill"][3 * j : 3 * j + 3])
                    self.assertEqual(
                        demo[: 4 - d] + demo[5 - d : 5], f["spacers"][4 * j : 4 * j + 4]
                    )
                    want_x = ((ab, cd)[key // 2] in (0, 3)) == (key % 2 == 0)
                    if task == "opposed" and t == 1:
                        want_x = not want_x
                    self.assertEqual(demo[6], x if want_x else y)
                    examples[key, t] = demo[6]
                self.assertEqual(set(examples), set(product(range(4), range(2))))
            if cd == 3:
                for mode in assess.SWAPS:
                    for group, left, right in assess.switches(mode):
                        a, b = combos[left], combos[right]
                        diff = [i for i in range(86) if a[i] != b[i]]
                        self.assertEqual(len(diff), 4)
                        for pos in diff:
                            self.assertEqual(pos % 10, 4 - d if mode == "keys" else 6)
                            self.assertLess(pos, 80)
                            self.assertEqual(
                                f["keys"].index(a[(pos // 10) * 10 + 4 - d]) // 2, group
                            )
                combos.clear()
        self.assertEqual(len(seen), 225280)
        self.assertFalse(combos)


def obs(u, h=0, choice=0, top=0):
    return dict(raw=u, h=h, choice=choice, top=top)


class Comparison(unittest.TestCase):
    def contrast(self, a, b):
        return assess.contrast(a, b, (1, -1), (0, 0))

    def test_common_change_only(self):
        a = [obs(0, 20), obs(0, -20)]
        r = self.contrast(a, a)
        self.assertEqual(r["advantage"], 0)
        self.assertEqual(r["correct_log"], 0.5)
        self.assertFalse(r["move"] or r["adjusted"] or r["adjusted_other"])

    def test_signed_information_with_constant_choices(self):
        a = [obs(1, 10), obs(-2, 10)]
        b = [obs(0.2, 10.5), obs(-0.3, 10.5)]
        r = self.contrast(a, b)
        self.assertEqual((r["move"], r["adjusted"], r["adjusted_other"]), (0, 1, 0))
        self.assertEqual(
            (r["correct_log"], r["correct_choice"], r["correct_top"]), (1, 0.5, 0.5)
        )
        self.assertEqual(r["advantage"], 1.25)
        silence = assess.silent([r])
        self.assertEqual(silence["log_points_same_both"], 1)

    def test_reversed_but_detectable(self):
        a = [obs(-3), obs(2)]
        b = [obs(0.2), obs(-0.1)]
        r = self.contrast(a, b)
        self.assertLess(r["advantage"], 0)
        self.assertEqual(r["correct_log"], 1)
        self.assertFalse(r["move"])
        self.assertGreater(self.contrast(b, a)["correct_log"] + r["correct_log"], 0.99)

    def test_blind_is_invariant(self):
        a = [obs(0.5), obs(-1)]
        b = [obs(1), obs(-1)]
        self.assertEqual(self.contrast(a, b)["correct_log"], 0)
        self.assertEqual(self.contrast([obs(1), obs(0.5)], b[::-1])["correct_log"], 0)
        self.assertEqual(self.contrast(a, [obs(-1.5), obs(0)])["correct_log"], 0.5)

    def test_strict_gate(self):
        p = {name: dict(low=1e-8) for name in assess.PRIMARY}
        self.assertTrue(assess.decision(p)["support"])
        p["ending_interaction"]["low"] = 0
        self.assertEqual(assess.decision(p)["failed"], ["ending_interaction"])

    def test_full_crossing(self):
        for mode in assess.SWAPS:
            for g in (0, 1):
                pairs = [(u, v) for i, u, v in assess.switches(mode) if i == g]
                self.assertEqual(
                    {state for z in pairs for state in z},
                    set(product(range(4), repeat=2)),
                )
                for a, b in pairs:
                    self.assertIn(a[g], (0, 3))
                    self.assertIn(b[g], (1, 2))
                    self.assertEqual(a[1 - g], b[1 - g])


if __name__ == "__main__":
    unittest.main()
