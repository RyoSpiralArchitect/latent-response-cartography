"""Additional offline checks for the ID-based reconstruction."""

import csv
import gzip
import hashlib
import tempfile
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze04 as a
import audit04 as b
from analyze04 import l, r


class ReplayTests(unittest.TestCase):
    def test_examples_are_not_just_labels(self):
        plan = l.manifest()
        ident, pair, seqs = next(l.batches(plan))
        frame = plan["frames"][0]
        original = b.physical(ident, pair, seqs, frame)
        seqs.reverse()
        modified = b.physical(ident, pair, seqs, frame)
        self.assertEqual(len(modified), 80)
        for key, (i, target, word) in original.items():
            self.assertEqual(modified[key], (79 - i, target, word))
        with self.assertRaises(ValueError):
            b.physical(ident, pair, [seqs[0]] * 80, frame)
        pos = ident[4] + ident[2] + 2
        seqs[0][pos] = pair[1 - pair.index(seqs[0][pos])]
        with self.assertRaises(ValueError):
            b.physical(ident, pair, seqs, frame)

    def test_two_offsets_can_cancel(self):
        plan = l.manifest()
        ident, pair, seqs = next(l.batches(plan))
        coords = b.physical(ident, pair, seqs, plan["frames"][0])
        arr = [0] * 80
        for key, (i, z, _) in coords.items():
            positive = key[-1] in ("a", "d0", "d1", "d2", "d3")
            arr[i] = 3 if positive == (z == pair[0]) else -3
        self.assertEqual(b.components(coords, pair, arr), (3, 3))
        self.assertEqual(r.signed(arr), 0)

    def test_factorial(self):
        self.assertEqual(
            b.contrasts(7, 2, 7, 2),
            dict(query=5, example=0, query_minus_example=5, interaction=0),
        )
        self.assertEqual(
            b.contrasts(7, 7, 2, 2),
            dict(query=0, example=5, query_minus_example=-5, interaction=0),
        )
        self.assertEqual(b.contrasts(1, -1, -1, 1)["interaction"], 2)

    def test_all_reference_modes(self):
        for m in r.MODES:
            self.assertEqual(b.base_of(m), r.ref(m))

    def test_header_and_source(self):
        raw = b"test,one\n1,2\n"
        meta = dict(
            r.expected(),
            rows=l.ROWS,
            readouts_sha256=hashlib.sha256(raw).hexdigest(),
            started_utc="2025-01-01T10:00:00+00:00",
            ended_utc="2025-01-01T10:01:00+00:00",
        )
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            simple = root / "readouts.csv"
            compressed = root / "readouts.csv.gz"
            with self.assertRaises(ValueError):
                list(a.lines(root, meta))
            simple.write_bytes(raw)
            self.assertEqual(
                list(csv.reader(a.lines(root, meta))), [["test", "one"], ["1", "2"]]
            )
            compressed.write_bytes(gzip.compress(raw, mtime=0))
            with self.assertRaises(ValueError):
                list(a.lines(root, meta))
            simple.unlink()
            self.assertEqual("".join(a.lines(root, meta)).encode(), raw)
            for name in (*r.expected(), "rows", "readouts_sha256"):
                with self.assertRaises(ValueError):
                    list(a.lines(root, {**meta, name: None}))
            with self.assertRaises(ValueError):
                list(a.lines(root, dict(meta, started_utc=meta["ended_utc"])))
            compressed.write_bytes(gzip.compress(raw + raw, mtime=0))
            with self.assertRaises(ValueError):
                list(a.lines(root, meta))

    def test_read_fails_closed(self):
        with (
            patch.object(a, "lines", return_value=iter(["fake,header\n"])),
            tempfile.TemporaryDirectory() as d,
        ):
            root = Path(d)
            (root / "run.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "header"):
                a.read(root)


if __name__ == "__main__":
    unittest.main()
