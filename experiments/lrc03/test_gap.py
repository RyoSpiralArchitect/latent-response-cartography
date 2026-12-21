"""Synthetic tests for stance, distractors, repetition, and both assignments."""

import hashlib
import sys
import unittest
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gap
import evaluate as e
from gap import base


class Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = gap.manifest()

    def test_inventory(self):
        frames = self.plan["frames"]
        self.assertEqual(len(frames), 44)
        words = {
            i
            for f in frames
            for key in ("keys", "probe", "fill", "word", "gaps")
            for i in f[key]
        }
        self.assertEqual(len(words), 44 * 46)
        old = base.manifest()
        x = gap.parent.manifest()
        for f in old["frames"] + old["probes"] + x["frames"]:
            self.assertTrue(
                words.isdisjoint(
                    f["keys"] + f["fill"] + f.get("words", []) + f.get("word", [])
                )
            )
        leads = {t for f in frames for t in f["fragment"]}
        self.assertEqual(len(leads), 88)
        self.assertTrue(leads.isdisjoint(t for f in x["frames"] for t in f["fragment"]))
        self.assertEqual({f["tail"][0] for f in frames}, {212})
        self.assertEqual(
            {f["tail"][1] for f in frames}, {t for g in old["groups"] for t in g}
        )

    def test_inputs(self):
        seen = set()
        for x, y, batch in gap.batches(self.plan):
            self.assertEqual(len(batch), 80)
            for i, ((k, kind, arm, m, o, q), seq) in enumerate(batch):
                self.assertEqual(len(seq), 59)
                self.assertEqual(seq[:-1], batch[(i + 40) % 80][1][:-1])
                self.assertNotEqual(seq[-1], batch[(i + 40) % 80][1][-1])
                # A space separates neighboring token IDs.
                seen.add(hashlib.sha256(" ".join(map(str, seq)).encode()).digest())
                f = self.plan["frames"][k]
                task, mode, probe, first, test = arm.split("_")
                bridge = f[kind.split("_")[1]]
                w = f["probe"][int(probe)]
                key = f["keys"][base.QUERIES.index(q)]
                self.assertEqual(seq[-1], bridge[int(test == "q")])
                self.assertEqual(
                    seq[-3:-1], [w, key] if mode == "adjacent" else [key, w]
                )
                self.assertEqual(seq[:-3], batch[(i % 40) // 10 * 10][1][:-3])
                if i % 10:
                    continue
                self.assertEqual(seq[2], bridge[int(first == "q")])
                self.assertEqual(seq[int(mode == "adjacent")], f["keys"][int(o < 0)])
                self.assertEqual([seq[7 * j + 3] for j in range(8)].count(x), 4)
                self.assertEqual([seq[7 * j + 3] for j in range(8)].count(y), 4)
                self.assertEqual(
                    [a for j, a in enumerate(seq[:56]) if j % 7 >= 4], f["fill"]
                )
                if mode in ("fresh", "switch"):
                    self.assertNotIn(w, seq[:-3])
                    self.assertNotIn(tuple(seq[-2:]), zip(seq[:55], seq[1:56]))
                elif mode == "same":
                    self.assertEqual(seq[:-3].count(w), 8)
                else:
                    self.assertEqual(
                        sum(tuple(seq[-2:]) == v for v in zip(seq[:55], seq[1:56])), 2
                    )
                spacers = seq[int(mode != "adjacent") : 56 : 7]
                if mode in ("adjacent", "fresh"):
                    self.assertEqual(spacers, f["gaps"])
                else:
                    self.assertEqual(
                        spacers, [f["probe"][int(probe) ^ (mode == "switch")]] * 8
                    )
                labels = {}
                for j in range(0, 56, 7):
                    a, t = seq[j + int(mode == "adjacent")], seq[j + 2]
                    labels.setdefault((a, t), []).append(seq[j + 3])
                self.assertEqual(len(labels), 4)
                for (a, t), answers in labels.items():
                    want = (a == f["keys"][0]) == (m == 1)
                    if task == "opposed" and t == bridge[1]:
                        want = not want
                    self.assertEqual(answers, [x, x] if want else [y, y])
        self.assertEqual(len(seen), 337920)

    def test_position_swap(self):
        for f in self.plan["frames"]:
            maybe = dict(frames=[f])
            groups = {}
            for _, _, batch in gap.batches(maybe):
                _, kind, tag, *_ = batch[0][0]
                task, mode, i, t, _ = tag.split("_")
                key = (kind, task, i, t)
                if mode == "adjacent":
                    groups[key] = [s for _, s in batch]
                elif mode == "fresh":
                    for (_, seq), adj in zip(batch, groups.pop(key), strict=True):
                        flipped = seq.copy()
                        for j in range(0, 57, 7):
                            flipped[j], flipped[j + 1] = flipped[j + 1], flipped[j]
                        self.assertEqual(flipped, adj)
            self.assertFalse(groups)


def fake(vals, top=False):
    return [
        dict(
            lo=v,
            top=(11 if v > 0 else 12) if top and v else 1,
            logpx=-10 + v / 2,
            logpy=-10 - v / 2,
            rankx=2,
            ranky=3,
            js=0.25,
        )
        for v in vals
    ]


def sample(data, task="opposed", top=False):
    rows = []
    for probe, first, m, o in product("01", "pq", (1, -1), (1, -1)):
        arm = f"{task}_fresh_{probe}_{first}_p"
        a, b = data(m)
        rows.append(
            e.cell(
                (0, "tail_fragment", arm, m, o, "a"), fake(a, top), fake(b, top), 11, 12
            )
        )
    return e.frame(rows)


def match(m, shift=0):
    return [shift + 2 * m, shift - 2 * m] + [0] * 8


class Scoring(unittest.TestCase):
    def test_joint(self):
        r = sample(lambda m: (match(m), match(-m)), top=True)
        self.assertEqual((r["joint"], r["four"], r["top"], r["J"]), (8, 16, 16, 2))
        self.assertEqual((r["joint_minus_D"], r["joint_minus_reverse"]), (1, 1))

    def test_margin_only(self):
        r = sample(lambda m: (match(m, -8), match(-m, -7)))
        self.assertEqual((r["joint"], r["four"], r["hits"], r["J"]), (8, 0, 0, 2))

    def test_constant_labels_and_reversal(self):
        r = sample(lambda m: (match(1), match(-1)))
        self.assertEqual((r["ordered"], r["reverse"], r["joint"], r["J"]), (8, 8, 0, 0))
        v = sample(lambda m: (match(-m), match(m)))
        self.assertEqual(
            (v["joint_reverse"], v["joint_minus_reverse"], v["J"]), (8, -1, -2)
        )

    def test_key_only(self):
        a, b = [
            sample(lambda m: (match(m), match(m)), task)
            for task in ("opposed", "parallel")
        ]
        self.assertEqual((a["ordered"], a["J"], b["ordered"]), (0, 0, 16))

    def test_fragment_only_and_zero_ties(self):
        r = sample(lambda m: ([2 * m] * 10, [-2 * m] * 10))
        self.assertEqual((r["ordered"], r["four"], r["J"]), (0, 0, 0))
        z = sample(lambda m: (match(0), match(0)))
        self.assertEqual((z["ordered"], z["tie"], z["top"]), (0, 16, 0))

    def test_sham_pairing(self):
        def sham(m):
            return [2 * m, -2 * m] + [2 * m] * 4 + [-2 * m] * 4

        r = sample(lambda m: (sham(m), sham(-m)))
        self.assertEqual(
            (r["joint_D"], r["joint_minus_D"], r["D_four"], r["J"]), (32, 0, 64, 0)
        )

        def split(m):
            u = [m, -m] + ([1, 1, 0, 0] if m == 1 else [0, 0, -1, -1]) + [0] * 4
            return u, [-z for z in u]

        v = sample(split)
        self.assertEqual((v["D_ordered"], v["joint_D"]), (32, 0))

    def test_gate(self):
        d = {kind: {k: dict(low=0.1) for k in e.PRIMARY} for kind in gap.KINDS}
        d["word_ascii"]["J"]["low"] = -1
        self.assertTrue(e.decide(d)["support"])
        d["tail_ascii"]["joint_minus_reverse"]["low"] = 0
        self.assertEqual(e.decide(d)["failed"], [["tail_ascii", "joint_minus_reverse"]])
        self.assertFalse(e.decide(d)["support"])


if __name__ == "__main__":
    unittest.main()
