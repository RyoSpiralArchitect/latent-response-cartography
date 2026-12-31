"""Descriptive audit of the five distances already present before LRC-08B."""

import argparse
from collections import Counter
import csv
import gzip
from itertools import groupby, pairwise
from pathlib import Path

PARENT = Path(__file__).resolve().parents[1] / "lrc08/data"
CHAINS = {
    "AB": ("A", "outer_8", "outer_4", "outer_2", "B"),
    "CD": ("C", "inner_8", "inner_4", "inner_2", "D"),
}


def describe(z):
    changes = sum(a != b for a, b in pairwise(z))
    return dict(
        pairs=1,
        edges=changes,
        changed=int(changes > 0),
        many=int(changes > 1),
        same_ends_changed_inside=int(changes > 0 and z[0] == z[-1]),
    )


def readings(payload, meta):
    binary, leaders = [], []
    X, Y = int(meta["X"]), int(meta["Y"])
    goal = (X, Y) if meta["polarity"] == "1" else (Y, X)
    for row in payload:
        odds = [float(row["lo_" + side]) for side in "pn"]
        binary.append(tuple(X if x > 0 else Y if x < 0 else -1 for x in odds))
        leaders.append(tuple(int(row["top_" + side]) for side in "pn"))
    return dict(
        binary=binary,
        leader=leaders,
        both=[q == goal for q in binary],
        both_top=[q == goal for q in leaders],
    )


def run(out):
    sums = {}
    with (
        (PARENT / "labels.csv").open() as fp,
        gzip.open(PARENT / "output.csv.gz", "rt") as gp,
    ):
        labels = {r["trial"]: r for r in csv.DictReader(fp)}
        for trial, chunk in groupby(csv.DictReader(gp), key=lambda r: r["trial"]):
            lab = labels[trial]
            if lab["arm"] != "map" or lab["style"] == "padded":
                continue
            data = {r["method"]: r for r in chunk}
            for way, chain in CHAINS.items():
                for direction in ("read", "turn"):
                    a = readings([data[c + "_" + direction] for c in chain], lab)
                    for key, v in a.items():
                        group = lab["style"], direction, way, key
                        sums.setdefault(group, Counter()).update(describe(v))
    with out.open("x", newline="") as fp:
        wr = csv.writer(fp, lineterminator="\n")
        wr.writerow(["style", "method", "path", "metric", *describe([0])])
        for k, r in sorted(sums.items()):
            if r["pairs"] != 1536:
                raise ValueError(k)
            wr.writerow([*k, *r.values()])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    run(cli.parse_args().out)
