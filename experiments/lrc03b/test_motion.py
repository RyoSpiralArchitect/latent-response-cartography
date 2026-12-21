"""Post hoc decomposition checks, including controls that exclude the tested pair."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import motion


class Motion(unittest.TestCase):
    def test_common_motion_can_mask_reversal(self):
        r = motion.decompose((9, 7), (-1, 1), 1)
        self.assertEqual((r["u"], r["v"], r["h"]), (1, 0, 4))
        self.assertTrue(r["track"] and r["same"] and not r["move"])
        r = motion.decompose((7, 9), (1, -1), -1)
        self.assertTrue(r["track"] and r["same"] and not r["move"])

    def test_tie_is_never_a_success(self):
        r = motion.decompose((1, 1), (1, 3), 1)
        self.assertFalse(r["track"] or r["move"] or r["same"])

    def test_shift_control(self):
        data = {}
        for sign, t in ((1, "p"), (-1, "q")):
            for m in (1, -1):
                data[t, m] = [m * (4 + sign), m * (4 - sign)] + [4 * m] * 8
        values, _ = motion.changes(data, 0)
        self.assertEqual(
            [values[k] for k in ("B", "B_same", "all_move", "all_centered", "n_six")],
            [1, 1, 0, 1, 4],
        )
        for j in range(1, 5):
            values, _ = motion.changes(data, j)
            self.assertEqual(values["n_six"], 0)

    def test_paired_control(self):
        data = {}
        for sign, t in ((1, "p"), (-1, "q")):
            for m in (1, -1):
                r = [0] * 10
                r[3] = m * (4 + 3.5 * sign)
                r[7] = m * (4 - 3.5 * sign)
                data[t, m] = r
        # The second unrelated pair must not contribute to its own reference.
        _, task = motion.changes(data, 0)
        self.assertFalse(any(task[0]["offsets"]))
        _, ctrl = motion.changes(data, 2)
        self.assertEqual(ctrl[0]["offsets"], [False])


if __name__ == "__main__":
    unittest.main()
