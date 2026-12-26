"""Token-pair selector. No protocol import, model, inventory, test result or target labels."""

import argparse
import csv
import gzip
import itertools
import math
from collections import defaultdict
from pathlib import Path

EPS = 1e-7
READERS = ("near", "unmasked", "split", "literal", "blind")
HEADER = (
    "group",
    "style",
    "method",
    "returned",
    "index",
    "direction",
    "eligible",
    "gap",
)
SOLO = ("group", "j", "top_p", "top_n", "gap_p", "gap_n", "js")
CAL = (
    "group",
    "style",
    "frame",
    "arm",
    "m",
    "o",
    "polarity",
    "mode",
    "j",
    "pos",
    "neg",
)
TEST = ("group", "style", "frame", "arm", "m", "o", "j", "pos", "neg", "top_p", "top_n")


def need(ok, key):
    if not ok:
        raise ValueError(key)


def reading(folder, name, header):
    path = folder / (name + ".csv")
    source = (
        path.open(encoding="ascii", newline="")
        if path.is_file()
        else gzip.open(str(path) + ".gz", "rt", encoding="ascii", newline="")
    )
    with source as fp:
        rows = csv.reader(fp)
        need(tuple(next(rows)) == header, name)
        for row in rows:
            need(len(row) == len(header), "record size")
            yield row


def pick(eligible, contrasts):
    """Choose one ordered pair. If no usable signal, flag a fallback to fixed pair 0."""
    need(
        len(eligible) == len(contrasts) == 8
        and all(math.isfinite(g) for g in contrasts),
        "selector inputs",
    )
    ranked = sorted((abs(g), j) for j, g in enumerate(contrasts) if eligible[j])
    margin = (
        0 if not ranked else ranked[-1][0] - (ranked[-2][0] if len(ranked) > 1 else 0)
    )
    if margin <= EPS:
        return 0, 0, 1, margin
    _, j = ranked[-1]
    return 1, j, 1 if contrasts[j] > 0 else -1, margin


def masks(folder):
    grouped = defaultdict(dict)
    for i, j, tp, tn, gp, gn, js in reading(folder, "solo", SOLO):
        i, j, tp, tn = map(int, (i, j, tp, tn))
        gp, gn, js = map(float, (gp, gn, js))
        need(
            j not in grouped[i]
            and 0 <= tp < 50304
            and 0 <= tn < 50304
            and 0 < gp < math.inf
            and 0 < gn < math.inf
            and 0 <= js < 0.694,
            "solo values",
        )
        grouped[i][j] = (
            tp == tn and 2 <= tp <= 50276 and min(gp, gn) >= 0.1 and js <= 0.05
        )
    need(all(set(row) == set(range(8)) for row in grouped.values()), "missing probes")
    return {i: [row[j] for j in range(8)] for i, row in grouped.items()}


def recover(folder):
    valid = masks(folder)
    data = defaultdict(dict)
    for i, style, f, arm, m, o, pole, mode, j, pos, neg in reading(
        folder, "support", CAL
    ):
        i, f, m, o, pole, j = map(int, (i, f, m, o, pole, j))
        key = (f, m, o)
        row = data[i, style]
        col = (arm, mode, j)
        need(i in valid and (col, key) not in row and pole in (1, -1), "list identity")
        g = (float(pos) - float(neg)) * pole / 2
        need(math.isfinite(g), "finite contrast")
        row[col, key] = g
    need({i for i, _ in data} == set(valid), "group mismatch")
    for (i, style), grid in sorted(data.items()):
        need(len(grid) == 512, "support coverage")
        contrasts = {}
        for arm, mode in itertools.product(("map", "split"), ("probe", "literal")):
            contrasts[arm, mode] = [
                math.fsum(
                    grid[(arm, mode, j), k]
                    for k in itertools.product(range(4), (1, -1), (1, -1))
                )
                / 16
                for j in range(8)
            ]
        for method in READERS:
            if method == "blind":
                selected = (0, 0, 1, 0.0)
            else:
                arm = "split" if method == "split" else "map"
                mode = "literal" if method == "literal" else "probe"
                flags = valid[i] if method in ("near", "split") else [True] * 8
                selected = pick(flags, contrasts[arm, mode])
            returned, j, direction, gap = selected
            yield i, style, method, returned, j, direction, sum(valid[i]), gap


def write(folder, dest):
    with dest.open("x", encoding="ascii", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(HEADER)
        w.writerows(recover(folder))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    write(args.folder, args.dest)
