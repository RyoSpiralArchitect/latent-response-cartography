import csv
import itertools
import json
import math
import sys
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_words as s
from score_words import sel, w, p


def fixture(loc, obj):
    with ExitStack() as stack:
        writers = {}
        for name, header in (
            ("solo", sel.SOLO),
            ("support", sel.CAL),
            ("test", sel.TEST),
        ):
            handle = stack.enter_context(
                (loc / (name + ".csv")).open("x", encoding="ascii", newline="")
            )
            writer = csv.writer(handle, lineterminator="\n")
            writers[name] = writer
            writer.writerow(header)
        for i in w.TEST:
            plan = w.design(obj, i)
            target, orientation = plan["target"], plan["flip"]
            for j in range(8):
                valid = i % 8 != 0
                writers["solo"].writerow(
                    (i, j, 15, 15 if valid else 14, 0.2, 0.3, 0.001)
                )
            for f, cell in itertools.product(range(8), w.CELLS):
                x, y = plan["frames"][f]["names"][:2]
                true = s.labels(plan, f, cell, "colon")
                for mode, j in itertools.product(
                    w.MODES if f < 4 else ("literal",), range(8)
                ):
                    good = cell[0] == "map" and j == target
                    direction = orientation * true if good else 0
                    prefix = [i, "colon", f, *cell]
                    if f < 4:
                        writers["support"].writerow(
                            [
                                *prefix,
                                true,
                                mode,
                                j,
                                100 + direction,
                                100 - direction,
                            ]
                        )
                    else:
                        a, b = (x, y) if direction > 0 else (y, x)
                        writers["test"].writerow(
                            [
                                *prefix,
                                j,
                                direction if good else 1,
                                -direction if good else 1,
                                a if good else 0,
                                b if good else 0,
                            ]
                        )
    sha = {k + ".csv": p.base.digest(loc / (k + ".csv")) for k in writers}
    (loc / "run.json").write_text(json.dumps(dict(synthetic=True, sha256=sha)))


class Selection(unittest.TestCase):
    def test_gate_and_return(self):
        for i in range(8):
            values = [0.2] * 8
            values[i] = -1.0
            self.assertEqual(sel.pick([True] * 8, values)[:3], (1, i, -1))
            self.assertEqual(sel.pick([False] * 8, values)[:3], (0, 0, 1))
        self.assertEqual(sel.pick([True] * 8, [0.2] * 8)[:3], (0, 0, 1))
        with self.assertRaises(ValueError):
            sel.pick([True] * 8, [math.nan] * 8)

    def test_orientation(self):
        for target, sign in itertools.product(w.SIGNS, repeat=2):
            u, v = (11, 12) if target * sign > 0 else (12, 11)
            pair = (target * sign, -target * sign, u, v)
            for d, score in ((sign, 2), (-sign, 0)):
                result = s.matches(pair, d, target, 11, 12)
                self.assertEqual(
                    (result["binary"], result["top"], result["reversed_top"]),
                    (score, score, 2 - score),
                )

    def test_real_layout(self):
        obj = json.loads((w.HERE / "inventory.json").read_bytes())
        for indices in (w.PILOT, w.TEST):
            seen = []
            for i in indices:
                plan = w.design(obj, i)
                seen.append((plan["target"], plan["flip"]))
                self.assertNotEqual(plan["target"], plan["foil"])
                for cell in w.CELLS:
                    for f in (0, 4):
                        s.labels(plan, f, cell, "gap")
            self.assertEqual(
                {seen.count(pair) for pair in itertools.product(range(8), w.SIGNS)},
                {len(indices) // 16},
            )

    def test_end_to_end_and_fallback(self):
        obj = json.loads((w.HERE / "inventory.json").read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fixture(root, obj)
            (root / "test.csv").rename(root / "removed")
            sel.write(root, root / "selected.csv")
            (root / "removed").rename(root / "test.csv")
            result = s.calculate(
                root, root, root / "selected.csv", root, obj, False, ("colon",), 100
            )
            self.assertTrue(
                result["recovered"] and result["binary"] and result["leader"]
            )
            self.assertEqual(result["returned"], 84)
            self.assertEqual(result["estimates"]["exact"]["count"], 84)
            for record in s.rows_csv(root / "summary.csv"):
                self.assertEqual(int(record["lists"]), 1536)

    def test_selection_score(self):
        rows = [
            dict(style=style, method=method, arm="map", binary=500, top=30, exact=5)
            for style, method in itertools.product(w.STYLES, ("near", "blind"))
        ]
        self.assertEqual(s.choose(rows)["style"], "colon")
        rows[-2]["exact"] = 6
        self.assertEqual(s.choose(rows)["style"], "gap")
        rows[2]["top"] = 31
        self.assertEqual(s.choose(rows)["style"], "arrow")
