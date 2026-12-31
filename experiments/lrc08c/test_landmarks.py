"""Extra examples for the post hoc paired leader comparison."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import landmarks as lm


class MatchedLeaders(unittest.TestCase):
    def test_paired_cancellation(self):
        labels = {
            k: dict(X="11", Y="22", style="hold", polarity=k) for k in ("1", "-1")
        }
        records = [
            dict(trial=k, tick=t, top_p=x, top_n=y)
            for k in labels
            for t, x, y in [(49152, "11", "22"), (16384, "22", "11")]
        ]
        (result,) = lm.paired(labels, records, "sham")
        self.assertEqual((result["gain"], result["loss"]), (1, 1))
        with self.assertRaises(ValueError):
            lm.paired(labels, records[:-1], "aim")

    def test_second_query_matters(self):
        ref = ((11, 11), (11, 22))
        self.assertEqual(lm.compare(ref, ref, ref), "same")
        other = ((31, 11), (11, 22))
        self.assertEqual(lm.compare(ref, ref, other), "different")
        self.assertEqual(lm.compare(ref, other, other), "other")
        self.assertEqual(lm.compare(ref, other, ref), "other")

    def test_widths_are_separate(self):
        a = dict(deg1="42.5", w1="different", w16="same", w128="same", w1024="other")
        b = dict(deg1="40", w1="same", w16="different", w128="same", w1024="same")
        result = lm.counts([a, b])
        self.assertEqual(result["median"], 41.25)
        self.assertEqual([result[f"same{w}"] for w in lm.WIDTHS], [1, 1, 2, 1])
        self.assertEqual([result[f"eligible{w}"] for w in lm.WIDTHS], [2, 2, 2, 1])
