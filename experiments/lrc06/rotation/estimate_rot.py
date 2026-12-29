"""Make signed unit vectors. No target coordinates or ninth response in estimate()."""

import argparse
import csv
import io
import itertools
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_rot as r
from plan_rot import d, p, require
import read06

EPS = 1e-7
HEADER = ("plane", "bank", "arm", "j", "eligible", "G", "weight", "predicted_sign")


def dot(x, y):
    return math.fsum(a * b for a, b in zip(x, y, strict=True))


def unit(x):
    norm = math.sqrt(dot(x, x))
    return [v / norm if norm > EPS else 0.0 for v in x]


def sign(x):
    return (x > EPS) - (x < -EPS)


def contrast(records):
    require(
        len(records) == 16 and all(label in (1, -1) for _, _, label in records),
        "list contract",
    )
    return math.fsum((left - right) * label for left, right, label in records) / 32


def estimate(mask, records):
    """Call separately per bank and arm. Its inputs are booleans and numeric triples."""
    require(
        len(mask) == len(records) == 8 and all(type(ok) is bool for ok in mask),
        "coordinate contract",
    )
    g = [contrast(row) if ok else 0.0 for ok, row in zip(mask, records, strict=True)]
    return g, unit(g)


def read(loc, name, header):
    with io.TextIOWrapper(
        read06.read_file(loc, name), encoding="ascii", newline=""
    ) as fp:
        rows = csv.reader(fp)
        require(tuple(next(rows)) == header, "schema")
        for row, key in zip(rows, r.keys(name), strict=True):
            require(
                len(row) == len(header) and row[: len(key)] == list(map(str, key)),
                "key",
            )
            yield key, row[len(key) :]


def word_mask(loc):
    result = {}
    for key, raw in read(loc, "solo.csv", r.SOLO):
        tp, tn = map(int, raw[:2])
        gp, gn, js = map(float, raw[2:])
        require(
            0 <= tp < 50304
            and 0 <= tn < 50304
            and 0 < gp < math.inf
            and 0 < gn < math.inf
            and 0 <= js < 0.694,
            "isolation",
        )
        result[key] = d.eligible(tp, tn, gp, gn, js)
    return result


def responses(loc):
    for key, raw in read(loc, "pairs.csv", r.PAIRS):
        a, b = map(float, raw[:2])
        require(
            math.isfinite(a)
            and math.isfinite(b)
            and all(0 <= int(x) < 50304 for x in raw[2:]),
            "readouts",
        )
        yield key, (a, b)


def write(file, header, rows):
    with file.open("x", encoding="ascii", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def extract(loc, out, plan):
    mask = word_mask(loc)
    table = {key: values for key, values in responses(loc) if key[-1] != r.DIM}
    require(len(table) == r.SIZE["pairs.csv"] * 8 // 9, "challenge held out")
    records = []
    for i, b, arm in itertools.product(range(r.N), range(2), r.ARMS):
        enabled = [mask[i, j] for j in range(8)]
        cols = []
        for j in range(8):
            row = []
            for f in range(b * 4, b * 4 + 4):
                polarity = p.frame(plan, i, f)["split_sign"] if arm == "split" else 1
                for m, o in r.CELLS:
                    row.append((*table[i, f, arm, m, o, j], m * o * polarity))
            cols.append(row)
        values, weights = estimate(enabled, cols)
        records.extend(
            (
                i,
                p.BANKS[b],
                arm,
                j,
                int(enabled[j]),
                values[j],
                weights[j],
                sign(values[j]),
            )
            for j in range(8)
        )
    write(out, HEADER, records)


def load_weights(file):
    values = {}
    with file.open("r", encoding="ascii", newline="") as fp:
        rows = csv.reader(fp)
        require(tuple(next(rows)) == HEADER, "vectors schema")
        for i, b, arm in itertools.product(range(r.N), p.BANKS, r.ARMS):
            v = []
            for j in range(8):
                row = next(rows)
                require(
                    len(row) == len(HEADER) and row[:4] == [str(i), b, arm, str(j)],
                    "weights index",
                )
                flag, g, w, pole = (
                    int(row[4]),
                    float(row[5]),
                    float(row[6]),
                    int(row[7]),
                )
                require(
                    flag in (0, 1)
                    and sign(g) == pole
                    and math.isfinite(g)
                    and math.isfinite(w)
                    and (flag or g == w == 0),
                    "masked weight",
                )
                v.append((bool(flag), g, w, pole))
            require([z[2] for z in v] == unit([z[1] for z in v]), "normalization")
            values[i, b, arm] = v
        require(next(rows, None) is None, "extra weight")
    return values


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("raw", type=Path)
    cli.add_argument("file", type=Path)
    args = cli.parse_args()
    extract(args.raw, args.file, r.manifest())
    print(p.base.digest(args.file))
