import json
import unittest
from design import HERE, panels, prefix


class Design(unittest.TestCase):
    def test_all_prompts(self):
        plan = json.loads((HERE / "panel.json").read_text())
        self.assertEqual(len(list(panels(plan))), 208)
        primary = set()
        for name, i, r in panels(plan):
            ids = {r["a"], r["b"], r["x"], r["y"], *r["fill"], *r["d"], *r["neutral"]}
            self.assertEqual(len(ids), 28)
            if name == "primary":
                self.assertFalse(primary & ids)
                primary.update(ids)
            for m, o in [(0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)]:
                seq = prefix(r, m, o)
                self.assertEqual(len(seq), 20)
                self.assertEqual([x for k, x in enumerate(seq) if k % 5 > 1], r["fill"])
                self.assertFalse(set(seq) & set(r["d"]))
                if not m:
                    self.assertEqual(seq[:2] + seq[5:7], r["neutral"])
                    self.assertFalse(set(seq) & {r["x"], r["y"], r["a"], r["b"]})
                else:
                    self.assertEqual(seq[::5], [r["a"], r["b"]][::o] * 2)
                    self.assertEqual(seq[1::5], [r["x"], r["y"]][:: m * o] * 2)
        self.assertEqual(len(primary), 128 * 28)
