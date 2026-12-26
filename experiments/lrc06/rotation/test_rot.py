import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_rot as grade
from score_rot import r, p, d, est


def planted(loc, obj):
    for name, header in zip(r.FILES, (r.SOLO, r.PAIRS, r.COORDS), strict=True):
        with (loc / name).open("x", encoding="ascii", newline="") as fp:
            w = csv.writer(fp, lineterminator="\n")
            w.writerow(header)
            for key in r.keys(name):
                if name == "solo.csv":
                    i, j = key
                    w.writerow((*key, 5, 5, 0.25, 0.25, 0.001))
                elif name == "targets.csv":
                    i, a, j = key
                    w.writerow((*key, int(j == (1 if a == "e" else 0))))
                else:
                    i, f, arm, m, o, j = key
                    g = 0.02 * m * o * (1 if arm == "map" and j in (0, 8) else 0)
                    w.writerow((*key, 50 + g, 50 - g, 10, 10))
    meta = dict(
        synthetic=True, sha256={name: p.base.digest(loc / name) for name in r.FILES}
    )
    (loc / "run.json").write_bytes(d.encode(meta))


class TestReader(unittest.TestCase):
    def test_mask_and_oblique_holdout(self):
        a = [[(0.1 * j, -0.1 * j, 1)] * 16 for j in range(9)]
        with self.assertRaises(ValueError):
            est.estimate([True] * 9, a)
        g, w = est.estimate([True] * 2 + [False] * 6, a[:8])
        self.assertEqual(g, [0, 0.1] + [0] * 6)
        self.assertEqual(w, [0, 1] + [0] * 6)
        self.assertEqual(est.estimate([False] * 8, a[:8]), ([0] * 8, [0] * 8))
        self.assertEqual(est.unit([0, est.EPS]), [0, 0])

    def test_mapping_and_heldout_separation(self):
        obj = r.manifest()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            planted(root, obj)
            # Omit targets entirely during estimation.
            (root / "targets.csv").rename(root / "removed")
            first = root / "estimates.csv"
            est.extract(root, first, obj)
            (root / "removed").rename(root / "targets.csv")
            result = grade.score(root, first, root, obj, 100)
            self.assertFalse(result["supported"])
            self.assertEqual(result["extra_counts"]["z_response"], 96)
            self.assertEqual(
                result["extra_counts"]["both"], 96
            )  # all zero coordinates abstain
            # 7 of the 8 coefficients in the planted vector are zero. Zeros cannot count as hits.
            self.assertEqual(result["estimates"]["A_hits"], 0.125)
            data = (root / "pairs.csv").read_text().splitlines()
            for j in range(9, len(data), 9):
                record = data[j].split(",")
                record[6], record[7] = record[7], record[6]
                data[j] = ",".join(record)
            (root / "pairs.csv").write_text("\n".join(data) + "\n")
            est.extract(root, root / "other.csv", obj)
            self.assertEqual(first.read_bytes(), (root / "other.csv").read_bytes())

    def test_joint_rule(self):
        point = {
            "eligible": 8,
            "A_hits": 7,
            "B_hits": 7,
            "A_cos": 0.6,
            "B_cos": 0.6,
            "A_advantage": 0.2,
            "B_advantage": 0.3,
            "both": 6,
            "z_sign": 1,
            "z_response": 1,
            "between": 0.62,
            "A_split": -0.4,
            "B_split": 0.3,
            "A_nuisance": 0,
            "B_nuisance": 0,
            "A_next": 0,
            "B_next": 0,
        }
        self.assertTrue(grade.summarize([point] * 96, 100)["supported"])
        for name, val in (
            ("A_advantage", 0),
            ("B_cos", 0.3),
            ("B_hits", 4),
            ("eligible", 0),
        ):
            result = grade.summarize([dict(point, **{name: val})] * 96, 100)
            self.assertFalse(result["supported"])
