"""Descriptive tables must not change the unit, direction or identity of an edge."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import details05 as tables


def pair():
    common = dict(
        plane="3",
        q="1",
        left="0",
        right="1",
        word="near",
        top1="8",
        top2="8",
        js="0.023",
        edge="u",
        oriented="1",
        robust="1",
    )
    return (
        dict(**common, axis="u", replicated="opposite"),
        dict(**common, axis="w", replicated="same"),
    )


class Tables(unittest.TestCase):
    def test_difference_on_crossing_only(self):
        for rows in (pair(), pair()[::-1]):
            (r,) = tables.routes(rows)
            self.assertEqual(
                (r["axis"], r["pattern"], r["robust_oriented"]), ("u", "cross_only", 1)
            )
        cross, hold = pair()
        cross.update(replicated="same", oriented="0")
        hold.update(replicated="opposite", oriented="0")
        (r,) = tables.routes([cross, hold])
        self.assertEqual(
            (r["pattern"], r["both_robust"], r["robust_oriented"]), ("hold_only", 1, 0)
        )

    def test_omission_is_distinct_from_reproduction(self):
        a, b = pair()
        b["robust"] = "0"
        (r,) = tables.routes([a, b])
        self.assertEqual(
            (r["pattern"], r["oriented"], r["robust_oriented"]), ("cross_only", 1, 0)
        )
        b.update(replicated="B_scale", oriented="0")
        (r,) = tables.routes([a, b])
        self.assertEqual((r["pattern"], r["oriented"]), ("unresolved", 0))

    def test_two_axes_must_describe_the_same_pair(self):
        a, b = pair()
        for change in (
            dict(axis="u"),
            dict(top1="19"),
            dict(js="0.02"),
            dict(plane="4"),
        ):
            with self.assertRaises(ValueError):
                list(tables.routes([a, b | change]))

    def test_bos_changing_the_word_preserves_the_responses(self):
        a, b = pair()
        fields = dict(
            plane="3", edge="u", left="0", near01="far", near10="near", no_margin="near"
        )
        sol = [
            dict(**fields, bos="0", word="near"),
            dict(**fields, bos="1", word="different"),
        ]
        rows = [
            r
            for r in tables.surfaces(sol, [a, b])
            if r["units"] and r["criterion"] == "word"
        ]
        self.assertEqual(
            [(r["bos"], r["label"]) for r in rows], [(0, "near"), (1, "different")]
        )
        for r in rows:
            self.assertEqual(
                (r["edges"], r["units"], r["robust_opposite"], r["robust_same"]),
                (1, 2, 1, 1),
            )

    def test_each_corner_counts_once(self):
        edges = [
            dict(bos="0", top1="9", top2="9"),
            dict(bos="0", top1="5", top2="5"),
            dict(bos="0", top1="9", top2="5"),
            dict(bos="0", top1="9", top2="5"),
        ]
        self.assertEqual(
            [(r["top"], r["vertices"]) for r in tables.leads(edges)], [(5, 2), (9, 2)]
        )
        with self.assertRaises(ValueError):
            list(tables.leads(edges[:-1]))
