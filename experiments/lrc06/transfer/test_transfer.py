import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_transfer as score
from score_transfer import a, r


class Transfer(unittest.TestCase):
    def test_require_every_change(self):
        old = [
            dict(plane=i, eligible=i % 9, **dict.fromkeys(score.FIELDS, 0))
            for i in range(96)
        ]
        new = [
            dict(plane=i, eligible=i % 9, **dict.fromkeys(score.FIELDS, 0.1))
            for i in range(96)
        ]
        self.assertTrue(score.differences(old, new, 100)["supported"])
        for row in new:
            row["B_advantage"] = 0.0
        self.assertFalse(score.differences(old, new, 100)["supported"])
        with self.assertRaises(ValueError):
            score.differences(old[::-1], new, 100)

    def test_pairing(self):
        old = json.loads((r.HERE / "frames.json").read_bytes())
        vocab = json.loads((a.HERE / "vocab.json").read_bytes())
        after = a.manifest()
        mapping = dict(zip(old["inventory"], vocab, strict=True))
        self.assertEqual(len(set(vocab)), 2560)
        self.assertNotEqual(after["paired"]["frames"], after["new"]["frames"])
        for left, right in zip(old["frames"], after["paired"]["frames"], strict=True):
            for field, items in left.items():
                target = (
                    [mapping[x] for x in items]
                    if field in ("tokens", "names")
                    else items
                )
                self.assertEqual(right[field], target)
