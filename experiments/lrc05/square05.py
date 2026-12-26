"""Descriptive decomposition of the four existing corners. See square.md for timing."""

import argparse
import csv
import math
import sys
from itertools import product
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze05
from plan05 import ARMS, AXES, GAPS, N, require

FILES = {"square.csv", "products.csv"}
PARTS = ("C", "J", "K", "I")
SIGN = {"u": (1, -1, -1, 1), "w": (1, 1, -1, -1)}


def dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def check(x, y, label):
    require(math.isclose(x, y, rel_tol=1e-12, abs_tol=1e-12), label)


def split(values, axis):
    x = SIGN[axis]
    y = SIGN["w" if axis == "u" else "u"]
    basis = [(1, i, j, i * j) for i, j in zip(x, y, strict=True)]
    z = [dot(values, col) / 4 for col in zip(*basis, strict=True)]
    for v, row in zip(values, basis, strict=True):
        check(dot(row, z), v, "square reconstruction")
    check(dot(z, z), dot(values, values) / 4, "mean square")
    return z


def products(a, b):
    n = len(a)
    require(n == len(b) and n > 1, "paired samples")
    paired = dot(a, b) / n
    other = math.fsum(
        x * y for i, x in enumerate(a) for j, y in enumerate(b) if i != j
    ) / (n * (n - 1))
    u, v = fmean(a), fmean(b)
    cov = dot([x - u for x in a], [y - v for y in b]) / (n - 1)
    check(paired - other, cov, "different-plane pairing")
    return paired, other, cov


def rows(folder, name):
    with (folder / (name + ".csv")).open(newline="") as fp:
        yield from csv.DictReader(fp)


def get_data(folder):
    data = {}
    for r in rows(folder, "responses"):
        v = int(r["point"])
        if v < 4:
            key = int(r["plane"]), int(r["q"]), r["axis"], int(r["frame"]), v
            require(key not in data, "duplicate corner")
            data[key] = {k: float(r[k]) for k in ARMS}
    base = {
        (int(r["plane"]), int(r["q"]), r["axis"], r["bank"]): r
        for r in rows(folder, "assignment")
    }
    require(
        len(data) == N * 2 * 2 * 8 * 4 and len(base) == N * 2 * 2 * 2, "square coverage"
    )
    return data, base


def decompose(data, base):
    items = {}
    for q, arm, axis, i in product(GAPS, ARMS, AXES, range(N)):
        z = []
        raw = []
        for bank, frames in [("A", range(4)), ("B", range(4, 8))]:
            points = [[data[i, q, axis, f, v][arm] for v in range(4)] for f in frames]
            columns = list(zip(*(split(x, axis) for x in points), strict=True))
            means = list(map(fmean, columns))
            raw.append(list(map(fmean, zip(*points, strict=True))))
            z.append(means)
            check(means[1], float(base[i, q, axis, bank][arm]), "J in assignment table")
            for part, val, values in zip(PARTS, means, columns, strict=True):
                items[q, arm, part, axis, i, bank] = dict(
                    q=q,
                    arm=arm,
                    component=part,
                    axis=axis,
                    plane=i,
                    bank=bank,
                    mean=val,
                    mean_square=dot(values, values) / 4,
                )
        check(dot(*z), dot(*raw) / 4, "A and B product")
    return items


def combine(items):
    for q, arm, part in product(GAPS, ARMS, PARTS):
        groups = []
        sizes = []
        for axis in AXES:
            a, b = [
                [items[q, arm, part, axis, i, k] for i in range(N)] for k in ("A", "B")
            ]
            sizes.extend(r["mean_square"] for r in a + b)
            groups.append(products([r["mean"] for r in a], [r["mean"] for r in b]))
        same, other, diff = map(fmean, zip(*groups, strict=True))
        yield dict(
            q=q,
            arm=arm,
            component=part,
            frames=8 * len(AXES) * N,
            mean_square=fmean(sizes),
            paired_count=len(AXES) * N,
            paired=same,
            other_count=len(AXES) * N * (N - 1),
            other=other,
            difference=diff,
        )


def run(folder, out):
    items = decompose(*get_data(folder))
    analyze05.table(out / "square.csv", list(items.values()))
    analyze05.table(out / "products.csv", list(combine(items)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.folder, args.out)
