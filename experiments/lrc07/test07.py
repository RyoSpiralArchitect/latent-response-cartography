import math
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import contrast07 as contrast
import decode07
import plan07 as a
import score07 as s
from plan07 import p, r, est


def fake_weights():
    one = [1.0] + [0.0] * 7
    two = [0.0, 1.0] + [0.0] * 6
    return {
        (i, arm): (one if arm == "map" else two)
        for i in range(a.N)
        for name in a.ARMS
        for suffix in a.SUFFIXES
        for arm in [name + suffix]
    }


def synthetic(loc, plan):
    trial_id = a.trials()
    labels = []
    outputs = []
    for (i, f, cell), trial in trial_id.items():
        frame = a.frame(plan, i, f)
        target = a.answers(frame, cell)
        labels.append([trial, i, f, *cell, target, *frame["names"][:2]])
        for name in s.METHODS:
            matched = name == "read" and cell[0] == "map"
            g = target * 0.01 if matched else 0
            outputs.append(
                [trial, name, 20 + g, 20 - g, 15, 15, 0.0 if g == 0 else 0.015]
            )
    est.write(loc / "labels.csv", a.LABELS, sorted(labels))
    est.write(loc / "output.csv", a.OUTPUT, sorted(outputs))


class Use(unittest.TestCase):
    def test_relative_flips(self):
        for x in (-1, 1):
            values = [2 + x * 0.001, 2 - x * 0.001, 2 - x * 0.001, 2 + x * 0.001]
            self.assertEqual(contrast.vote(values), x)
            self.assertEqual(contrast.vote(values[::-1]), x)
            self.assertEqual(contrast.vote([values[k] for k in (1, 0, 3, 2)]), -x)
        self.assertEqual(contrast.vote([4.0] * 4), 0)

    def test_only_marker(self):
        plan = a.build(list(range(4, 1945)))
        second = a.change_marker(plan, list(range(3000, 3384)))
        for first, last in zip(plan["frames"], second["frames"], strict=True):
            for cell in a.STEMS:
                x = p.templates(first, "u", *cell) + p.suffix(first, 1, 1)
                y = p.templates(last, "u", *cell) + p.suffix(last, 1, 1)
                self.assertEqual(
                    [j for j in range(len(x)) if x[j] != y[j]], [*range(4, 96, 8), 101]
                )
                self.assertEqual(a.answers(first, cell), a.answers(last, cell))
        with self.assertRaises(ValueError):
            a.change_marker(plan, [3000] * 384)

    def test_limit(self):
        self.assertEqual(decode07.decode(0.0000002, 0), 0)
        self.assertEqual(decode07.decode(-1.9, -2.0), 1)
        self.assertEqual(decode07.decode(2.0, 2.1), -1)
        with self.assertRaises(ValueError):
            decode07.decode(math.inf, 0.0)

    def test_equal_norm(self):
        weights = fake_weights()
        weights[0, "map"] = est.unit([0.4, -0.8, 0.01, 0.1, 0.4, 0.5, 0.3, 0.2])
        controls = a.actions(weights, 0)
        self.assertEqual(set(controls), set(a.SLOTS) - {"repeat"})
        for x in controls.values():
            self.assertAlmostEqual(est.dot(x, x), 1)
        self.assertAlmostEqual(est.dot(controls["read"], controls["turn"]), 0)
        self.assertEqual(controls["strongest"], [0.0, -1.0] + [0.0] * 6)
        self.assertEqual(a.strongest([0.0] * 8), [0.0] * 8)

    def test_blind_decode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            template = a.build(list(range(4, 1945)))
            synthetic(root, template)
            (root / "labels.csv").rename(root / "removed")
            decode07.run(root / "output.csv", root / "bits.csv")
            (root / "removed").rename(root / "labels.csv")
            table = s.join(root, root / "bits.csv", template)
            score = s.decide(list(s.results_by_group(table)), 100)
            self.assertTrue(score["paired"]["supported"])
            full = list(contrast.sets(table, template, ""))
            negative = list(contrast.sets(table, template, "_U"))
            self.assertTrue(contrast.decision(full, 100)["supported"])
            self.assertFalse(contrast.decision(negative, 100)["supported"])
            self.assertFalse(score["native"]["supported"])
            row = next(
                z
                for z in s.summarize(table)
                if z["method"] == "read" and z["arm"] == "map"
            )
            self.assertEqual(row["silent_hit"], a.TOTAL // 2)
            self.assertEqual(row["binary"], a.TOTAL // 2)
            self.assertEqual(row["both"], 0)
            for summary in s.mirrored(table):
                if summary["method"] == "read":
                    self.assertEqual(summary["hits"], summary["sets"])
            rows = (root / "labels.csv").read_text().splitlines()
            damaged = rows[1].split(",")
            damaged[6] = str(-int(damaged[6]))
            rows[1] = ",".join(damaged)
            (root / "labels.csv").write_text("\n".join(rows) + "\n")
            with self.assertRaises(ValueError):
                s.join(root, root / "bits.csv", template)

    def test_labels(self):
        plan = a.build(list(range(4, 1945)))
        self.assertEqual(len(set(a.trials().values())), a.TOTAL)
        for fr in plan["frames"]:
            for m, o in r.CELLS:
                self.assertEqual(a.answers(fr, ("map", m, o)), m * o)
                ids = p.templates(fr, "u", "map", m, o)
                changed = p.templates(fr, "u", "split", m, o)
                self.assertEqual(
                    [j for j in ids if j >= 0], [j for j in changed if j >= 0]
                )
