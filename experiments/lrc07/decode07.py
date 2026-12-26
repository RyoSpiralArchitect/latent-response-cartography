"""One unknown mapping, two interventions. No access to calibration or scoring files."""

import argparse
import csv
import math
from pathlib import Path

EPS = 1e-7
HEADER = ("trial", "method", "bit", "binary_p", "binary_n")


def sign(x):
    return int(x > 0) - int(x < 0)


def decode(plus, minus):
    if not (math.isfinite(plus) and math.isfinite(minus)):
        raise ValueError("nonfinite odds")
    g = (plus - minus) / 2
    return sign(g) if abs(g) > EPS else 0


def run(src, dest):
    with (
        src.open("r", encoding="ascii", newline="") as fp,
        dest.open("x", encoding="ascii", newline="") as out,
    ):
        w = csv.writer(out, lineterminator="\n")
        w.writerow(HEADER)
        for row in csv.DictReader(fp):
            a, b = float(row["lo_p"]), float(row["lo_n"])
            w.writerow((row["trial"], row["method"], decode(a, b), sign(a), sign(b)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("src", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    run(args.src, args.dest)
