"""Directional changes on the previous angle by length grid."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prior
from transitions import Pair


class Radius(unittest.TestCase):
    def test_six_points(self):
        for result, expected in [
            (("000", "111"), (1, 1, 0, 0)),
            (("110", "111"), (1, 0, 0, 0)),
            (("111", "000"), (0, 0, 1, 1)),
            (("111", "100"), (0, 0, 1, 0)),
        ]:
            b, d = result
            counts = prior.counts(
                dict(
                    B_low_unit_high=b,
                    D_low_unit_high=d,
                    AB_five="01110",
                    CD_five="11011",
                )
            )
            self.assertEqual(
                tuple(
                    counts[x]
                    for x in ("original_gain", "all_gain", "original_loss", "all_loss")
                ),
                expected,
            )
            self.assertEqual(counts["AB_only_inside"], 1)
            self.assertEqual(counts["CD_only_gap"], 1)

    def test_legacy_endpoint_indices(self):
        # The B point has the long radius. D has unit radius.
        values = {x.name: Pair(2.0, -3.0, 31, 20, 0.02) for x in prior.q.a.GRID}
        values["D"] = Pair(2.0, -3.0, 10, 20, 0.01)
        values["B_low"] = values["D"]
        leader = prior.describe(values, (10, 20), "leader", (10, 20))
        binary = prior.describe(values, (10, 20), "binary", (10, 20))
        self.assertEqual(
            leader,
            dict(
                B_low_unit_high="100",
                D_low_unit_high="010",
                AB_five="00000",
                CD_five="00001",
            ),
        )
        self.assertEqual(binary["AB_five"], "11111")
        self.assertEqual(
            prior.describe(values, (20, 10), "binary", (10, 20))["AB_five"], "00000"
        )
