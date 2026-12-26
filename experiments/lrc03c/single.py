"""Post hoc reading of the mapping from four queries to one example list.

Used on the C factorial design and again on its H subset. The scorer sees
the two query pairs and two endings, but no other list or orientation label.
"""

import csv
import gzip
import json
import math
import random
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assess
from matched import DIST, TASKS, ORDERS, HERE, require
import score

VIEWS = ("odds", "choice", "top")
GROUPS = ("ab", "cd")


def observations(lo, top, x, y):
    return lo, (lo > 0) - (lo < 0), (top == x) - (top == y)


def difference(p, q, opposed):
    a, b = p
    c, d = q
    return (a - b + (-1 if opposed else 1) * (c - d)) / 4


def predict(table, opposed, view):
    """Only scalars from this example list are used."""
    return tuple(
        difference(*([table[t, k][view] for k in pair] for t in "pq"), opposed)
        for pair in GROUPS
    )


def answers(states):
    return tuple(1 if n in (0, 3) else -1 for n in states)


def credit(value):
    return 1.0 if value > 0 else 0.0 if value < 0 else 0.5


def change(first, second):
    # Sign-free, and invariant to simultaneously exchanging a and b
    # (or c and d) in both lists. Used only for the two-list comparison.
    def strength(pair):
        a, b = pair
        return sum(
            abs((first[t, a][0] - first[t, b][0]) - (second[t, a][0] - second[t, b][0]))
            for t in "pq"
        )

    return strength("ab") - strength("cd")


def collect(path, modes):
    frames = json.loads((HERE / "frames.json").read_bytes())["frames"]
    arms = defaultdict(lambda: defaultdict(dict))
    with gzip.open(path / "readouts.csv.gz", "rt", newline="") as fp:
        for r in csv.DictReader(fp):
            intervention = "panel" in r
            if (intervention and r["panel"] != "four_keys") or r["query"] not in tuple(
                "abcd"
            ):
                continue
            d, order, end = r["tag"].split("_")
            if intervention:
                task = r["family"]
                k, ab, cd = map(int, (r["frame"], r["state1"], r["state2"]))
                require(d == "4" and task == "opposed", "H subset")
            else:
                task = r["task"]
                k, ab, cd = map(int, (r["k"], r["state_ab"], r["state_cd"]))
            x, y = frames[k]["pair"]
            for mode in modes:
                prefix = mode + "_" if intervention else ""
                table = arms[task, int(d), mode][k, order, ab, cd]
                index = end, r["query"]
                require(index not in table, "duplicate query")
                table[index] = observations(
                    float(r[prefix + "lo"]), int(r[prefix + "top"]), x, y
                )
    return arms


def summarize(arm, tables, draws):
    task, d, mode = arm
    require(
        len(tables) == 1408 and all(len(t) == 8 for t in tables.values()), "coverage"
    )
    changed = []
    for frame, order, ab, cd in product(range(44), ORDERS, range(4), range(4)):
        first = tables[frame, order, ab, cd]
        if ab in (0, 3):
            changed.append(credit(change(first, tables[frame, order, ab ^ 2, cd])))
        if cd in (0, 3):
            changed.append(credit(-change(first, tables[frame, order, ab, cd ^ 2])))
    require(len(changed) == 1408, "key swaps")
    for view, name in enumerate(VIEWS):
        oriented = []
        joint = []
        clusters = [[] for _ in range(22)]
        for (frame, order, ab, cd), values in tables.items():
            ds = predict(values, task == "opposed", view)
            result = [m * v for m, v in zip(answers((ab, cd)), ds, strict=True)]
            points = [credit(z) for z in result]
            oriented.extend(result)
            joint.append(math.prod(points))
            clusters[frame // 2].extend(points)
        require(all(len(c) == 128 for c in clusters), "unit size")
        stats = assess.interval(list(map(mean, clusters)), draws)
        yield dict(
            task=task,
            gap=d,
            mode=mode,
            view=name,
            groups=len(oriented),
            correct=sum(v > 0 for v in oriented),
            ties=oriented.count(0),
            wrong=sum(v < 0 for v in oriented),
            accuracy=stats["estimate"],
            low=stats["low"],
            high=stats["high"],
            above_half=sum(mean(c) > 0.5 for c in clusters),
            signed_mean=mean(oriented),
            lists=len(joint),
            both_points=sum(joint),
            both_rate=mean(joint),
            two_list_points=sum(changed) if view == 0 else "",
            two_list_rate=mean(changed) if view == 0 else "",
        )


def export(path, out, modes=None):
    rng = random.Random(2233)
    draws = [rng.choices(range(22), k=22) for _ in range(20000)]
    groups = collect(path, modes or ("clean",))
    keys = (
        product(TASKS, DIST, ("clean",))
        if modes is None
        else (("opposed", 4, m) for m in modes)
    )
    rows = []
    for arm in keys:
        rows.extend(summarize(arm, groups.pop(arm), draws))
    require(not groups, "extra arm")
    score.save(out, rows)
    return rows


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
