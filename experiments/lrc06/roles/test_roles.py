import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_roles as s
from score_roles import r, p, d
from test_score06 import fixture


def planted(index):
    rows = []
    for i in range(r.N):
        for e in range(4):
            for code in r.CODES:
                win = code[index] == "U" if index is not None else code == "UUU"
                rows.append(
                    dict(
                        plane=i,
                        edge=e,
                        code=code,
                        eligible=1,
                        map_success=int(win),
                        map_unsigned=0,
                        split_axis=0,
                    )
                )
    return rows


class TestRoles(unittest.TestCase):
    def test_isolate_each_role(self):
        for index, name in enumerate(s.ROLES):
            data = planted(index)
            result = s.decision(s.record(data), 100)
            self.assertEqual(result["leading"], name)
            self.assertTrue(result["supported"])
            self.assertEqual(
                result["role_comparisons"]["estimates"][name]["estimate"], 1
            )
            last = list(s.switches(data))[-1]
            self.assertEqual(last["gained"], 384)
        result = s.decision(s.record(planted(None)), 100)
        self.assertTrue(result["supported"])
        self.assertIsNone(result["leading"])

    def test_no_eligible_group(self):
        data = planted(2)
        for z in data:
            z["eligible"] = 0
        result = s.decision(s.record(data), 100)
        self.assertIsNone(result["leading"])
        self.assertFalse(result["supported"])

    def test_parse_every_arm(self):
        info = json.loads((r.HERE / "inventory.json").read_bytes())
        base, mapping = r.make(info)
        _, table = fixture()
        for code in r.CODES:
            frames = [r.switch(fr, mapping, code) for fr in base["frames"][:8]]
            for j, fr in enumerate(frames):
                orig = p.frame(base, 0, j)
                self.assertEqual(
                    [x == y for x, y in zip(fr["names"], orig["names"], strict=True)],
                    [ch == "L" for ch in [code[0], code[0], code[1]]],
                )
                self.assertEqual(fr["tokens"] == orig["tokens"], code[2] == "L")
            pairs = {(0, 2, e): (18, 18, 0.2, 0.3, 0.04) for e in range(4)}
            for row in s.per_edge(table, dict(frames=frames), 0, code, pairs):
                self.assertEqual(row["map_success"], 1)
                self.assertEqual(row["split_axis"], 0 if code in r.ENDPOINTS else "")

    def test_edges(self):
        self.assertEqual(len(list(r.keys(1, 1))), 320)
        self.assertEqual(d.EDGES, (("u", 0, 1), ("u", 3, 2), ("w", 0, 3), ("w", 1, 2)))
