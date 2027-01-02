"""Verify the decisions displayed in the four-width comparison."""

import csv
from pathlib import Path
import tempfile
import unittest
import sys
import json
import re

sys.path.insert(0, str(Path(__file__).resolve().parent))
import display as ui
from display import c, q
from test_boundary import LAB, GOOD, BAD, OTHER


def sample():
    values = []
    for w in c.WIDTHS:
        left = 15 // w * w
        for t, r in [(left, BAD), (left + w, OTHER if w > 1 else GOOD)]:
            values.append(list(map(str, (LAB.trial, "AB", 15, w, t, *r))))
    return values


class PrecisionDisplay(unittest.TestCase):
    def test_states(self):
        item = ui.collect(sample(), None)["2"]["AB"]["15"]
        self.assertEqual(
            item, [BAD.state(), GOOD.state()] + [BAD.state(), OTHER.state()] * 3
        )
        self.assertFalse(ui.collect(sample(), {3}))

    def test_malformed(self):
        rows = sample()
        for bad in (rows[::-1], rows[1:], rows * 2):
            with self.assertRaises(ValueError):
                ui.collect(bad, None)

    def test_reference_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def write(name, rows):
                with (root / name).open("w", newline="") as fp:
                    csv.writer(fp).writerows(rows)

            write("widths.csv", [c.WIDTH_HEADER, *sample()])
            write("close.csv", [q.CLOSE])
            with self.assertRaisesRegex(ValueError, "width coverage"):
                list(ui.precision_data(root, None))
            write(
                "close.csv",
                [q.CLOSE, *[(LAB.trial, "AB", 15, side) for side in [0, 1]]],
            )
            (html,) = ui.precision_data(root, None)
            states = json.loads(re.search('id="w2">([^<]+)</script>', html).group(1))
            self.assertEqual(states["AB"]["15"][0], list(BAD.state()))

    def test_study_label(self):
        before, after = ui.template()
        self.assertNotIn("LRC-08B", before + after)
        self.assertIn("LRC-08C", before)
        self.assertIn("drawPrecision(k);", after)
        self.assertIn('id="precision"', before)
        self.assertIn("default-src 'none'", before)
        self.assertIn("FP32", after)
