"""An alternate platform's square must not excuse other discrepancies."""

import io
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rounding05 as check

HEADER = "plane,bos,edge,source,mode,step,top"
KEY = ("1", "0", "u", "2")


def path_of(row):
    raw = HEADER + "\n" + row + "\n"
    sample = Mock()
    sample.name = "solo_moves.csv"
    sample.open.return_value = io.StringIO(raw)
    sample.read_bytes.return_value = raw.encode()
    return sample


class Replay(unittest.TestCase):
    def test_native_mismatch(self):
        with self.assertRaisesRegex(ValueError, "native length"):
            check.multiplied(path_of("1,0,u,2,rest,4.0,12"), {KEY: (5.0, 4.0)})

    def test_wrong_mode(self):
        with self.assertRaisesRegex(ValueError, "missing lengths"):
            check.multiplied(path_of("1,0,u,2,pc,4.0,12"), {KEY: (4.0, 4.0)})

    def test_other_fields_remain_visible(self):
        results = []
        for top in (10, 11):
            result, diff = check.multiplied(
                path_of(f"1,0,u,2,rest,3.0,{top}"), {KEY: (3.0, 3.0000000000000004)}
            )
            self.assertEqual(diff, {2: ("3.0", "3.0000000000000004")})
            results.append(result)
        self.assertNotEqual(*results)

    def test_same_multiplication(self):
        native, product = check.length(53.72275162831351, 52.77127521009757)
        self.assertEqual(product, 10.066109239304085)
        self.assertGreater(native, 0)
        self.assertEqual(check.length(5, 3), (4, 4))
