"""Cross the recorded template inventory and challenge the final receipts."""

import copy
import itertools
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify
import flips08
from verify import a, ev

if Path(verify.__file__).resolve() != Path(__file__).with_name("verify.py").resolve():
    raise ImportError("wrong verifier")


class TemplateTest(unittest.TestCase):
    def test_change_includes_wrong_to_wrong(self):
        for x, y, t in itertools.product((None, 1, 2, 3), (None, 1, 2, 3), (1, 2)):
            r = flips08.changes(x, y, t)
            self.assertEqual(r["gain"] - r["loss"], int(y == t) - int(x == t))
            self.assertEqual(r["changed"], r["gain"] + r["loss"] + r["other"])
            self.assertEqual(r["other"], int(x != t and y != t and x != y))

    def test_examples(self):
        panels, ids, _, _ = a.manifest()
        for k, fr in panels["fresh"].items():
            first = panels["short"][k]
            self.assertNotEqual(first["order"], fr["order"])
            self.assertEqual(first["tokens"][60:64], fr["tokens"][60:64])
        distinct = set()
        for i, f, (style, arm, m, o) in ids.values():
            fr = panels[style][i, f]
            x, y = fr["names"][:2]
            seq = a.old.stem(fr, a.layout(style), (arm, m, o))
            distinct.add(tuple(seq))
            step = 8 if style == "padded" else 4
            for j in range(0, len(seq), step):
                cue, marker, answer, newline = [
                    seq[j + k] for k in ((2, 4, 5, 7) if step == 8 else (0, 1, 2, 3))
                ]
                self.assertEqual((marker, newline), (27, 187))
                if arm == "map" and cue in (-1, -3):
                    self.assertEqual(
                        answer, x if m * o * (1 if cue == -1 else -1) > 0 else y
                    )
        self.assertEqual(len(distinct), 9216)

    def test_receipt_guards(self):
        r = verify.metadata()
        expected = [
            [i, f, style, arm, key]
            for i, f in ((0, 0), (0, 3), (95, 0), (95, 3))
            for style, arm, key in itertools.product(
                ("short", "fresh", "padded"), ("map", "split"), ("read", "turn")
            )
        ]
        ev.check_direct(r, expected)
        for bad in (-1, 1e-6, float("nan")):
            changed = copy.deepcopy(r)
            changed["direct"][0][-1] = bad
            with self.assertRaises(ValueError):
                ev.check_direct(changed, expected)
        with self.assertRaises(ValueError):
            ev.check_direct(r, expected[1:])
        self.assertEqual(r["prompts"], 663552)
        self.assertEqual(r["direct_prompts"], 1728)
        self.assertEqual(r["experiment"], "LRC-08")
        self.assertEqual(r["tree"], verify.TREE)
        self.assertEqual(r["commit"], verify.RUN)


if __name__ == "__main__":
    unittest.main()
