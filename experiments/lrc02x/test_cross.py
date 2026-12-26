"""Reconstruct the required answers directly from displayed examples."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross
import analyze
from cross import base


def bindings(seq):
    b = {}
    for i in range(0, len(seq) - 2, 6):
        b.setdefault(tuple(seq[i : i + 2]), []).append(seq[i + 2])
    return b


class Layout(unittest.TestCase):
    def test_inventory(self):
        frames = cross.manifest()["frames"]
        self.assertEqual(len(frames), 44)
        words = {i for f in frames for i in f["word"] + f["fill"] + f["keys"]}
        self.assertEqual(len(words), 44 * 36)
        earlier = base.manifest()
        for f in earlier["frames"] + earlier["probes"]:
            self.assertTrue(
                words.isdisjoint(f["keys"] + f["fill"] + f.get("words", []))
            )
        self.assertEqual(
            {y for g in earlier["groups"] for y in g}, {f["tail"][1] for f in frames}
        )
        self.assertEqual({f["tail"][0] for f in frames}, {212})
        self.assertEqual(len({t for f in frames for t in f["fragment"]}), 88)

    def test_prompts(self):
        plan = cross.manifest()
        seen = set()
        for x, y, batch in cross.batches(plan):
            self.assertEqual(len(batch), 80)
            for i, ((k, kind, tag, m, o, q), seq) in enumerate(batch):
                seen.add(tuple(seq))
                f = plan["frames"][k]
                task, first, test = tag.split("_")
                bridge = f[kind.split("_")[1]]
                self.assertEqual(seq[0], f["keys"][0 if o == 1 else 1])
                self.assertEqual(seq[1], bridge[int(first == "q")])
                self.assertEqual(seq[-2], f["keys"][base.QUERIES.index(q)])
                self.assertEqual(seq[-1], bridge[int(test == "q")])
                self.assertEqual(seq[:-1], batch[(i + 40) % 80][1][:-1])
                self.assertNotEqual(seq[-1], batch[(i + 40) % 80][1][-1])
                self.assertEqual(len(seq), 26 if task == "single" else 50)
                if i % 10:
                    continue
                mapping = bindings(seq)
                self.assertEqual(len(mapping), 2 if task == "single" else 4)
                fs = [v for j, v in enumerate(seq[:-2]) if j % 6 >= 3]
                self.assertEqual(fs, f["fill"][: len(fs)])
                for (key, t), answers in mapping.items():
                    want_x = (key == f["keys"][0]) == (m == 1)
                    if task == "opposed" and t == bridge[1]:
                        want_x = not want_x
                    self.assertEqual(answers, [x, x] if want_x else [y, y])
        self.assertEqual(len(seen), 84480)


def fake(vals, top):
    return [
        dict(lo=v, top=t, rankx=2, ranky=3, logpx=-4, logpy=-4 - v, js=0)
        for v, t in zip(vals + 8 * [0], top + 8 * [0], strict=True)
    ]


class Recount(unittest.TestCase):
    def test_key_only_or_prefix_only_fails(self):
        ab = fake([2, -2], [1, 2])
        for p, q in [(ab, ab), (fake([1, 1], [1, 1]), fake([-1, -1], [2, 2]))]:
            r = analyze.pair(0, "word_ascii", "opposed", "p", 1, 1, [p, q], 1, 2)
            self.assertEqual((r["four"], r["four_top"], r["effect"]), (0, 0, 0))

    def test_reversal_and_sham(self):
        ab = fake([2, -2], [1, 2])
        ba = fake([-3, 3], [2, 1])
        for group, sign in ((ab, 1), (ba, -1)):
            for j in range(2, 10):
                group[j]["lo"] = sign * (1 if j < 6 else -1)
        r = analyze.pair(0, "word_ascii", "opposed", "q", -1, -1, [ba, ab], 1, 2)
        self.assertEqual(
            (r["four"], r["four_top"], r["sham_four"], r["effect"]), (1, 1, 4, 1.5)
        )

    def test_perfect_lookup(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            table = root / "readouts.csv"
            with table.open("w", newline="") as fp:
                w = csv.writer(fp, lineterminator="\n")
                w.writerow(base.COLUMNS)
                for x, y, batch in cross.batches(cross.manifest()):
                    for i, (key, seq) in enumerate(batch):
                        values = bindings(seq).get(tuple(seq[-2:]), [None])
                        # Default to X on unobserved (key, bridge) pairs.
                        choose = values[0] != y
                        w.writerow(
                            [
                                *key,
                                2 if choose else -2,
                                -1 if choose else -3,
                                -3 if choose else -1,
                                1 if choose else 2,
                                2 if choose else 1,
                                x if choose else y,
                                -1,
                                "" if i < 40 else 0.6,
                            ]
                        )
            meta = dict(
                experiment="LRC-02X",
                panel_sha256=cross.PLAN,
                inputs_sha256=cross.INPUTS,
                weights_sha256=base.MODEL,
                tokenizer_sha256=base.TOKENIZER,
                lock_sha256=base.LOCK,
                rows=84480,
                step=143000,
                threads=8,
                device="cpu",
                dtype="float64",
                readouts_sha256=base.digest(table),
            )
            (root / "run.json").write_text(json.dumps(meta))
            result = analyze.analyze(root, root / "out")
            self.assertEqual(set(result), set(cross.KINDS))
            for record in result.values():
                a = record["single"]
                self.assertEqual(
                    (a["matched"], a["swapped"], a["gain"], a["loss"]), (352, 0, 352, 0)
                )
                for task in ("parallel", "opposed"):
                    r = record[task]
                    self.assertEqual(
                        (
                            r["four"],
                            r["four_top"],
                            r["sham_four"],
                            r["both_assignments"],
                        ),
                        (352, 352, 0, 176),
                    )
                    self.assertEqual(r["minus_sham"]["ci95"], [1, 1])


if __name__ == "__main__":
    unittest.main()
