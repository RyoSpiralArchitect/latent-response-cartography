"""The offline reader must not lose local crossings or confuse split labels."""

import base64
import csv
import gzip
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import explore as viewer
import plan as q
from test_boundary import BAD, LAB, GOOD, OTHER


class Viewer(unittest.TestCase):
    def test_island_return_and_delay(self):
        points = [
            [0, *BAD],
            [1, *OTHER],
            [2, *GOOD],
            [3, *BAD],
            [4, *GOOD],
            [q.LIMIT, *GOOD],
        ]
        edges = {str(k): [0, 1] for k in range(4)}
        for path, goal in (
            ("arc", ["0101", "0101", 4, 1]),
            ("split", ["1010", "1010", 4, 0]),
        ):
            self.assertEqual(viewer.outcome(LAB._asdict(), path, points, edges), goal)
        edges["2"].pop()
        with self.assertRaisesRegex(ValueError, "missing replay"):
            viewer.outcome(LAB._asdict(), "arc", points, edges)

    def test_off_grid_and_orphan(self):
        lab = LAB._asdict()
        with self.assertRaisesRegex(ValueError, "missing replay"):
            viewer.outcome(lab, "AB", [[0, *BAD], [q.LIMIT, *GOOD]], {"0": [0, 1]})
        with self.assertRaisesRegex(ValueError, "unmatched replay"):
            viewer.outcome(lab, "AB", [[0, *BAD], [q.LIMIT, *BAD]], {"0": [0, 1]})

    def test_template_escaping(self):
        raw = {"token": "</script><script>1</script> & 日本語"}
        encoded = viewer.safe_json(raw)
        self.assertNotIn("<", encoded)
        self.assertEqual(json.loads(encoded), raw)
        with self.assertRaises(ValueError):
            viewer.packed([float("nan")])

    def test_portable_subset(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)

            def write(name, rows):
                with (root / name).open("w", newline="") as fp:
                    csv.writer(fp).writerows(rows)

            (root / "run.json").write_text('{"synthetic":true}')
            write("labels.csv", [q.Label._fields, LAB, LAB._replace(trial=9)])
            write("close.csv", [q.CLOSE])
            for name in q.PATHS:
                write(
                    name + ".csv",
                    [q.RAW, *[(i, k, *GOOD) for i in [LAB.trial, 9] for k in q.GRID]],
                )
            target = root / "local.html"
            viewer.build(root, target, only={9})
            html = target.read_text()
            self.assertNotIn('id="t2"', html)
            self.assertNotIn("<!--MEASURED_POINTS-->", html)
            body = re.search('id="t9">([^<]+)</script>', html).group(1)
            index = json.loads(
                re.search('id="outcomes">([^<]+)</script>', html).group(1)
            )
            bundle = json.loads(gzip.decompress(base64.b64decode(body)))
            self.assertEqual(tuple(bundle), q.PATHS)
            self.assertEqual(bundle["arc"][0][-1], [q.LIMIT, *GOOD])
            self.assertEqual(index["9"][q.PATHS.index("split")], ["0", "0", 0, 0])
            self.assertEqual(index["9"][q.PATHS.index("arc")], ["1", "1", 0, 0])
            with self.assertRaises(FileExistsError):
                viewer.build(root, target, only={9})
            with self.assertRaisesRegex(ValueError, "unknown trial"):
                next(viewer.payload(root, None, {1}))
