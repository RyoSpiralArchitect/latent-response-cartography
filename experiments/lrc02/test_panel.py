"""Synthetic checks of all layouts, paired scoring and the frozen decision."""

import csv
import hashlib
import json
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel as p
import score as s


class Panel(unittest.TestCase):
    def setUp(self):
        self.plan = p.manifest()

    def test_inventory(self):
        a = self.plan
        tails = [i for group in a["groups"] for i in group]
        self.assertEqual(len(set(tails)), 44)
        self.assertNotIn(212, tails)
        self.assertEqual(len(a["frames"]), 11 * 12)
        self.assertEqual(len(a["probes"]), 40)
        self.assertEqual(
            Counter(Counter(tuple(f["spaces"]) for f in a["probes"]).values()), {4: 10}
        )
        contexts = [
            i
            for f in a["frames"] + a["probes"]
            for i in f["keys"] + f["fill"] + f.get("words", [])
        ]
        self.assertEqual(len(set(contexts)), 172 * 22 + 40 * 2)
        self.assertTrue(set(contexts).isdisjoint(tails))
        by_id = {int(i): bytes.fromhex(v) for i, v in a["bytes"].items()}
        self.assertEqual(by_id[212], b"\x81")
        for k, f in enumerate(a["frames"]):
            self.assertEqual(len(set([f["demo"], *f["prefix"]])), 5)
            for x in a["groups"][k // 12]:
                self.assertEqual(len(by_id[x]), 1)
                self.assertTrue(128 <= by_id[x][0] < 192)
                for u in [f["demo"], *f["prefix"]]:
                    self.assertEqual(len((by_id[u] + by_id[x]).decode()), 1)

    def test_layout_and_balance(self):
        leads = Counter()
        for k, name, x, y, arms in p.panels(self.plan):
            f = p.frame(self.plan, k, name)
            self.assertEqual(len(arms), 12 if name in p.PAIRS else 7)
            expected = p.MATCHES if name in p.PAIRS else p.CONTROL
            self.assertCountEqual(arms.keys(), [a for pair in expected for a in pair])
            for tag, (demo, test) in arms.items():
                direct = tag == "direct"
                step = 5 if direct else 6
                for m, o in p.CELLS:
                    seqs = p.prompts(f, x, y, (demo, test), m, o)
                    self.assertEqual(len(seqs), 10)
                    seq = seqs[0]
                    self.assertEqual(
                        seq[: 20 if direct else 24 : step], f["keys"][:2][::o] * 2
                    )
                    self.assertEqual(
                        seq[step - 4 : 4 * step : step], [x, y][:: m * o] * 2
                    )
                    self.assertEqual(
                        [
                            i
                            for j in range(4)
                            for i in seq[(j + 1) * step - 3 : (j + 1) * step]
                        ],
                        f["fill"],
                    )
                    if not direct:
                        self.assertEqual(seq[1:24:6], [demo] * 4)
                    for q, t in zip(f["keys"], seqs, strict=True):
                        self.assertEqual(
                            t, seq[: step * 4] + ([q] if direct else [q, test])
                        )
            if name in p.PAIRS:
                offset = 0 if name == "left" else 2
                for j, w in enumerate("xy"):
                    before = arms["merge_" + w]
                    after = arms["both_" + w]
                    self.assertEqual(before, (f["demo"], f["prefix"][offset + j]))
                    self.assertEqual(after, (f["demo"], f["prefix"][2 - offset + j]))
                    self.assertNotEqual(before[1], after[1])
                    leads[k, w, before[1]] += 1
                    leads[k, w, after[1]] -= 1
        self.assertEqual(len(leads), 132 * 4)
        self.assertTrue(all(v == 0 for v in leads.values()))

    def test_every_input(self):
        h = hashlib.sha256()
        sizes = Counter()
        for x, y, rows in p.batches(self.plan):
            p.inputs_hash(rows, h)
            n = len(rows[0][1])
            self.assertTrue(
                all(
                    len(seq) == n and seq.count(x) == 2 and seq.count(y) == 2
                    for _, seq in rows
                )
            )
            sizes[len(rows), n] += 1
        self.assertEqual(sizes, {(80, 26): 1720, (40, 26): 664, (40, 21): 464})
        self.assertEqual(h.hexdigest(), p.INPUTS)

    def test_layout_rejects_bad_sign(self):
        with self.assertRaises(ValueError):
            p.prompts(self.plan["frames"][0], 212, 123, (None, None), 1, 0)


def fake(a, b, ds, m=1, o=1, tops=(7, 7)):
    q = [
        dict(lo=v, top=t, js=None, logpx=v - 1000, logpy=-1000, rankx=2, ranky=3)
        for v, t in zip([a, b, *ds], [*tops, *([7] * 8)], strict=True)
    ]
    return s.cell(q, 10, 20, m, o)


def factorial(shift, signal=2, sham=0):
    rows = {
        (m, o): fake(
            shift + m * signal,
            shift - m * signal,
            [shift + m * sham] * 4 + [shift - m * sham] * 4,
            m,
            o,
        )
        for m, o in p.CELLS
    }
    s.block(rows)
    return rows[1, 1]


class Endpoints(unittest.TestCase):
    def test_offset_only_rescue(self):
        a, b = factorial(-680), factorial(0)
        r = s.change(a, b, "x")
        self.assertEqual((a["raw"], a["relative"], a["adjusted"]), (0, 1, 2))
        self.assertEqual((r["gain"], r["tracked_gain"], r["loss"]), (1, 1, 0))
        self.assertEqual((r["center_sufficient"], r["spread_sufficient"]), (1, 0))
        self.assertEqual((r["delta_D_logp"], r["delta_adjusted"]), (680, 0))
        self.assertEqual(s.change(b, a, "x")["net_tracked"], -1)

    def test_uniform_flip_is_not_recovery(self):
        r = s.change(factorial(-680), factorial(130), "y")
        self.assertEqual((r["dominance_swap"], r["gain"], r["eligible"]), (1, 0, 1))
        self.assertEqual((r["delta_D_logp"], r["delta_D_other"]), (0, 810))

    def test_new_signal_or_control_is_not_preserved_signal(self):
        for a in (factorial(5, 0), factorial(5, 1, 1)):
            r = s.change(a, factorial(5, 6, 6), "x")
            self.assertEqual(
                (r["gain"], r["tracked_gain"], r["spread_sufficient"]), (1, 0, 1)
            )
            self.assertEqual(r["delta_controlled"], 0)

    def test_key_only_fixed_difference(self):
        rows = {(m, o): fake(2, -2, [0] * 8, m, o) for m, o in p.CELLS}
        s.block(rows)
        self.assertEqual(sum(r["raw"] for r in rows.values()), 2)
        self.assertFalse(any(r["both_maps"] or r["adjusted"] for r in rows.values()))
        del rows[-1, -1]
        with self.assertRaises(ValueError):
            s.block(rows)

    def test_boundaries_and_whole_vocabulary(self):
        self.assertEqual(fake(0, -1, [0] * 8)["raw"], 0)
        self.assertEqual(fake(-1, 1, [0] * 8, -1)["strong"], 1)
        self.assertEqual(fake(-1, 1, [0] * 8, -1, tops=(20, 10))["top_both"], 1)
        self.assertEqual(fake(1, -1, [0] * 8, tops=(-1, 20))["top_both"], 0)
        with self.assertRaises(ValueError):
            fake(-1, 1, [0] * 8, tops=(10, 20))

    def test_input_corruption(self):
        key = (1, "left", "merge_x", 1, -1, "a")
        valid = list(map(str, key)) + ["1", "-1", "-2", "1", "2", "10", "-1", ""]
        self.assertEqual(s.read_one(valid, key, 10, 20, False)["lo"], 1)
        for i, v in [
            (3, "-1"),
            (5, "b"),
            (6, "nan"),
            (7, "-4"),
            (8, "inf"),
            (9, "2"),
            (11, "20"),
            (12, "0.01"),
            (13, "0.9"),
        ]:
            row = valid.copy()
            row[i] = v
            with self.assertRaises(ValueError):
                s.read_one(row, key, 10, 20, False)
        with self.assertRaises(ValueError):
            s.read_one(valid, key, 10, 20, True)

    def test_quartet_gate(self):
        record = {k: 1.0 for k in s.PRIMARY + s.DESCRIPTIVE}
        g = [[record] * 192 for _ in range(11)]
        self.assertTrue(s.decision(g)[1]["support"])
        record["net_tracked"] = 0
        self.assertEqual(s.decision(g)[1]["failed"], ["net_tracked"])
        with self.assertRaises(ValueError):
            s.decision(g[:-1])


class Rehearsal(unittest.TestCase):
    def test_full_synthetic_panel(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            table = base / "readouts.csv"
            with table.open("w", newline="") as fp:
                w = csv.writer(fp, lineterminator="\n")
                w.writerow(p.COLUMNS)
                for x, y, rows in p.batches(p.manifest()):
                    for j, (key, _) in enumerate(rows):
                        _, _, arm, m, o, q = key
                        # Assignment signal persists. Only one candidate is suppressed.
                        delta = {"a": 2 * m, "b": -2 * m}.get(q, 0)
                        lx = -5 + delta - 20 * (arm == "merge_x")
                        ly = -5 - 20 * (arm == "merge_y")
                        w.writerow(
                            [
                                *key,
                                lx - ly,
                                lx,
                                ly,
                                2 + (lx < ly),
                                2 + (ly < lx),
                                0,
                                -1,
                                0 if j >= 40 else "",
                            ]
                        )
            meta = dict(
                weights_sha256=p.MODEL,
                panel_sha256=p.PANEL,
                inputs_sha256=p.INPUTS,
                tokenizer_sha256=p.TOKENIZER,
                lock_sha256=p.LOCK,
                rows=p.ROWS,
                step=143000,
                threads=8,
                device="cpu",
                dtype="float64",
                readouts_sha256=p.digest(table),
            )
            (base / "run.json").write_text(json.dumps(meta))
            result = s.score(base, base / "score")
            self.assertTrue(result["support"])
            self.assertEqual(result["metrics"]["delta_D_logp"]["mean"], 20)
            self.assertEqual(result["metrics"]["net_tracked"]["mean"], 1)
            with (base / "score/transitions.csv").open() as fp:
                row = next(csv.DictReader(fp))
            self.assertEqual(
                [row[k] for k in ("gain", "loss", "tracked_gain", "top_gain")],
                ["2112", "0", "2112", "0"],
            )
            with table.open("a") as fp:
                fp.write("unexpected\n")
            with self.assertRaisesRegex(ValueError, "digest"):
                s.read(base, p.manifest())


if __name__ == "__main__":
    unittest.main()
