"""Crossovers retain the same list and handle a tied or inactive query as a miss."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import trace_reuse as t
import audit07 as a


class PairCheck(unittest.TestCase):
    def test_matched_queries(self):
        same = a.count(2.0, 1.0, 3, 3, 3, 4, 1, 1)
        reverse = a.count(-2.0, 12.0, 4, 3, 3, 4, 1, 1)
        both = a.count(3.0, -4.0, 3, 4, 3, 4, 1, 1)
        tied = a.count(1.0, 1.0, 3, 3, 3, 4, 1, 1)
        info = {i: dict(plane=str(i), style="short") for i in range(3)}
        data = {
            i: dict(small_read=x, **{kind: y for kind in t.COMPARE})
            for i, (x, y) in enumerate(((same, both), (both, reverse), (tied, tied)))
        }
        rows = t.transitions({0: "unchanged", 1: "changed", 2: "empty"}, info, data)
        table = {
            (z["source"], z["small_read"]): z
            for z in rows
            if z["action"] == "wide_read"
        }
        self.assertEqual(table["total", "all"]["pairs"], 3)
        self.assertEqual(table["total", "silent"]["pairs"], 2)
        self.assertEqual(table["total", "silent"]["both_top"], 1)
        self.assertEqual(table["unchanged", "silent_hit"]["groups_both_top"], 1)
        self.assertEqual(table["total", "other"]["top_reverse"], 1)
        self.assertEqual(table["empty", "silent_miss"]["groups_both_top"], 0)
