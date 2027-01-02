"""Cross-check the self-contained word viewer with the published, ordered rows."""

import base64
import csv
import gzip
import struct
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan09 as p
import reader09 as reader
import rows09 as io


def decoded(d, code):
    return struct.iter_unpack("<" + code, base64.b64decode(d, validate=True))


class Vote(unittest.TestCase):
    def test_vote_uses_another_word_in_the_other_context(self):
        rows = [[1, -1], [1, 1], [-1, 1], [-1, -1]]
        self.assertEqual(
            reader.predict(rows, [[0, -3], [-3, 0]]),
            [[-1, -1], [1, -1], [1, 1], [-1, 1]],
        )

    def test_rounded_tie(self):
        self.assertEqual(
            reader.predict([[1, 1], [1, -1]], [[0, 4e-7], [4e-7, 0]]),
            [[0, 0], [0, 0]],
        )

    def test_reject_self_vote(self):
        with self.assertRaises(ValueError):
            reader.predict([[1, 1], [1, -1]], [[1, 0], [0, 1]])


class Archive(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = reader.build()

    def test_js_indices_and_agreement_at_both_ends(self):
        # Mirror the little-endian arrays and row-major indices used in the page.
        d = self.d
        self.assertEqual(d["names"], {})
        self.assertEqual(len(d["ids"]), 368)
        n = len(d["ids"])
        metrics = list(decoded(d["metrics"], "ddd"))
        self.assertEqual(len(metrics), n * (n - 1) // 2)
        with gzip.open(io.data("find") / "map.csv.gz", "rt") as f:
            field = ["counted", "embedding", "solo"][d["choice"]]
            for i, row in enumerate(csv.DictReader(f)):
                self.assertEqual(metrics[i][0], float(row[field]))
        signs = {k: [v for (v,) in decoded(s, "b")] for k, s in d["bits"].items()}
        with (io.data("confirm") / "ends.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 80)
        for row in rows:
            i, j = int(row["i"]), int(row["j"])
            a, b = sorted((i, j))
            index = a * (2 * n - a - 1) // 2 + b - a - 1
            self.assertEqual(
                metrics[index][1:], (float(row["js"]), float(row["cosine"]))
            )
            for stage, x in signs.items():
                self.assertEqual(len(x), 2 * p.N * n)
                hits = sum(
                    x[q + i] * x[q + n + j] + x[q + j] * x[q + n + i]
                    for q in range(0, len(x), 2 * n)
                )
                self.assertAlmostEqual(50 + 25 * hits / p.N, float(row[stage]))

    def test_output_order_and_swaps(self):
        d = self.d
        self.assertEqual(len(d["keys"]), 2 * p.N)
        r = p.inventory()
        for fr, saved, demo in zip(
            p.panel(r, "confirm"), d["keys"], d["demonstrations"], strict=True
        ):
            self.assertEqual([*fr["keys"], *fr["answers"]], saved)
            self.assertEqual(sum(u != v for _, u, v in demo), 4)
            for col in (1, 2):
                prompt = [
                    value
                    for line in demo
                    for value in (line[0], p.COLON, line[col], p.NL)
                ]
                self.assertEqual(fr["lists"][col - 1], prompt)
        it = iter(decoded(d["outputs"], "dHdH"))
        ids = set(d["ids"])
        count = 0
        for (_, _, word), data in io.responses(
            io.data("confirm"), r, "confirm", d["ids"]
        ):
            if word in ids:
                self.assertEqual(next(it), data[:4])
                count += 1
        self.assertIsNone(next(it, None))
        self.assertEqual(count, 2 * p.N * len(ids))

    def test_displayed_votes_and_no_hidden_external_dependencies(self):
        d = self.d
        self.assertEqual(d["choice"], 0)
        pairs = zip(
            decoded(d["votes"], "b"), decoded(d["bits"]["confirm"], "b"), strict=True
        )
        total = sum(v * s for (v,), (s,) in pairs)
        self.assertAlmostEqual(
            50 + 50 * total / (len(d["ids"]) * 2 * p.N), d["found"]["map"][0]
        )
        txt = (p.HERE / "viewer09.html").read_text(encoding="utf-8")
        self.assertEqual(txt.count("__LRC09_DATA__"), 1)
        self.assertIn("default-src 'none'", txt)
        self.assertNotIn("<script src", txt)


if __name__ == "__main__":
    unittest.main()
