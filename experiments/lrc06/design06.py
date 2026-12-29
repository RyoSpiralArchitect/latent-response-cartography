"""LRC-06 sampling and word criterion. No model or task labels in selection."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lrc05"))
import schema05 as s  # noqa: F401
from schema05 import p, require as require

PARENT = "fdc4ffa50753bac1c3b4f7437b34aa50c611cea6"
PRE = 64
N = 128
PILOT = 206060000
SEED = 206061000
STEPS = tuple(range(7))
EDGES = tuple(
    (a, i, p.peer(i, a)) for a in p.AXES for i in range(4) if p.side(i, a) == 1
)
SOLO = ("plane", "k", "edge", "pos", "neg", "top_p", "top_n", "gap_p", "gap_n", "js")


def eligible(tp, tn, gp, gn, js):
    return tp == tn and 2 <= tp <= 50276 and min(gp, gn) >= 0.1 and js <= 0.05


def solo_table(file, n, steps):
    records = {}
    with file.open("r", encoding="ascii", newline="") as fp:
        rows = csv.reader(fp)
        require(tuple(next(rows)) == SOLO, "solo columns")
        for i in range(n):
            for k in steps:
                points = {}
                for e, (_, a, b) in enumerate(EDGES):
                    row = next(rows)
                    require(tuple(map(int, row[:5])) == (i, k, e, a, b), "edge index")
                    tp, tn = map(int, row[5:7])
                    gp, gn, js = map(float, row[7:])
                    for point, t, g in ((a, tp, gp), (b, tn, gn)):
                        require(
                            0 <= t < 50304
                            and 0 < g < math.inf
                            and points.setdefault(point, (t, g)) == (t, g),
                            "solo point",
                        )
                    require(0 <= js <= math.log(2) + 1e-12, "invalid JS")
                    records[i, k, e] = (tp, tn, gp, gn, js)
        require(next(rows, None) is None, "extra solo row")
    return records


def coverage(table, n, k):
    selected, js, same = [], [], 0
    for i in range(n):
        for e in range(4):
            info = table[i, k, e]
            js.append(info[-1])
            same += int(info[0] == info[1])
            if eligible(*info):
                selected.append(i)
    return dict(
        k=k,
        h=2.0 ** (-k),
        edges=len(js),
        same_top=same,
        eligible=len(selected),
        planes=len(set(selected)),
        median_js=median(js),
    )


def choose(counts):
    require([d["k"] for d in counts] == list(STEPS), "distance ladder")
    for d in counts[1:]:
        if d["eligible"] >= 128 and d["planes"] >= 40:
            return dict(k=d["k"], adequate=True)
    return dict(k=6, adequate=False)


def selection(path):
    table = solo_table(path, PRE, STEPS)
    counts = [coverage(table, PRE, k) for k in STEPS]
    return dict(**choose(counts), counts=counts)


def encode(obj):
    return (json.dumps(obj, indent=2, allow_nan=False, sort_keys=True) + "\n").encode()


def word_rows(i, ks, tops, gaps, distances):
    for j, k in enumerate(ks):
        for e, (_, a, b) in enumerate(EDGES):
            x, y = 4 * j + a, 4 * j + b
            yield (
                i,
                k,
                e,
                a,
                b,
                tops[x],
                tops[y],
                gaps[x],
                gaps[y],
                distances[4 * j + e],
            )
