import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit06 as audit
from score06 import p, CELLS
import panel06 as h
import read06
import score06 as sc
from test_score06 import fixture


class TestAudit(unittest.TestCase):
    def test_planted(self):
        plan, t = fixture()
        # Real slot layouts, both split polarities and a flat alias.
        obj = h.json.loads((h.HERE / "frames.json").read_bytes())
        fr = obj["frames"][:8]
        for j in range(8):
            plan["frames"][j] = fr[j]

        def stream():
            for f in range(8):
                for key in h.keys(0, f):
                    yield dict(zip(h.HEADER, (*key, *t[key[1:]]), strict=True))

        tables = audit.read_plane(stream(), fr)
        for e in range(4):
            row = sc.classify(
                t, plan, {(0, 2, e): (13, 13, 0.4, 0.4, 0.01)}, 0, e, 1, 2
            )
            self.assertEqual(audit.audit_edge(row, tables)[0], 1)
            row["success"] = 0
            with self.assertRaises(ValueError):
                audit.audit_edge(row, tables)

    def test_regain_signs_from_actual_slots(self):
        f = h.json.loads((h.HERE / "frames.json").read_bytes())["frames"]
        self.assertEqual({v["split_sign"] for v in f[:4]}, {1, -1})
        for fr in f[:8]:
            for a in p.AXES:
                for m, o in CELLS:
                    for arm in p.ARMS:
                        ids = p.templates(fr, a, arm, m, o)
                        sign = audit.recover(fr, ids, a, arm)
                        self.assertEqual(
                            sign, m * o * (fr["split_sign"] if arm == "split" else 1)
                        )
        ids = p.templates(f[0], "u", "map", 1, 1)
        ids[ids.index(-5) + 3] = f[0]["names"][1]
        with self.assertRaises(ValueError):
            audit.recover(f[0], ids, "u", "map")

    def test_calculated_rows(self):
        f = h.json.loads((h.HERE / "frames.json").read_bytes())["frames"][0]
        self.assertEqual(len(f["tokens"]), 68)
        first = next(h.keys(0, 0))
        values = [*first, -0.3, 1, 0.4, 0.001, 0.02]
        self.assertEqual(read06.parse(list(map(str, values)), first).js_u, 0.001)
