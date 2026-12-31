"""Report measured changes in query coordinates without new model evaluations."""

import argparse
from collections import Counter, defaultdict
import csv
from functools import lru_cache
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as q
from plan import require, LIMIT
from primary import write_csv
from readings import lines

FILES = ("locations.csv", "matching.csv", "frames.csv")
NAMES = (
    "midpoint",
    "separation",
    "half_deg",
    "phase_deg",
    "dot_d",
    "dot_e",
    "key_distance",
)
METRICS = ("binary", "leader")


def rows(directory, name):
    with lines(directory, name + ".csv") as fp:
        yield from csv.DictReader(fp)


@lru_cache(maxsize=1)
def axes():
    data = json.loads((q.HERE / "vectors.json").read_bytes())["projection"]
    targets = defaultdict(list)
    for r in rows(q.old.SOURCE, "targets"):
        targets[int(r["plane"]), r["axis"]].append(float(r["weight"]))
    turns = q.a.actions()
    result = {}
    for i, rec in enumerate(data):
        if rec is not None:
            v = turns[i]["turn"]
            result[i] = (
                rec[0],
                rec[1],
                math.sumprod(v, targets[i, "d"]),
                math.sumprod(v, targets[i, "e"]),
            )
    return result


def coordinate(i, path, k):
    a, b, u, v = axes()[i]
    m, h, phi = q.geometry(path, k)
    phase = None
    if path == "turn":
        a, b = u, v
    if path in ("aim", "sham"):
        phase = math.degrees(phi)
        a = math.sqrt(1 - b * b) * math.sin(phi) if path == "aim" else 0
    side = 1 / math.sqrt(2)
    d = math.sqrt((m - side) ** 2 + (h - side) ** 2 + math.sqrt(2) * h * (1 - a))
    return m, 2 * h, math.degrees(math.atan2(h, m)), phase, a, b, d


def gap(a, b):
    """Minimum and maximum distance between points of two closed intervals."""
    return max(0, a[0] - b[1], b[0] - a[1]), max(abs(a[0] - b[1]), abs(b[0] - a[1]))


def compare(x, y):
    """x and y are right ticks of the first entries on AB and CD."""
    require(1 <= x <= LIMIT and 1 <= y <= LIMIT, "entry")

    def scaled(t):
        h = q.H0 + t * (q.H1 - q.H0)
        return (h * q.M1 / q.M0 - q.H0) / (q.H1 - q.H0)

    ab = (x - 1) / LIMIT, x / LIMIT
    cd = (y - 1) / LIMIT, y / LIMIT
    ray = tuple(scaled(t) for t in ab)
    if ray[0] < 0 or ray[1] > 1:
        return None
    d, r = gap(ab, cd), gap(ray, cd)
    best = "distance" if d[1] < r[0] else "angle" if r[1] < d[0] else "unresolved"
    return best, abs(sum(ab) - sum(cd)) / 2, abs(sum(ray) - sum(cd)) / 2


def match(table, ids, metric):
    totals = Counter()
    err_h, err_a = [], []
    for n in ids:
        b, d = table[n, "AB"], table[n, "CD"]
        totals["ab"] += b[metric] == "01"
        totals["cd"] += d[metric] == "01"
        if b[metric] == d[metric] == "01":
            totals["both"] += 1
            r = compare(int(b["first_" + metric]), int(d["first_" + metric]))
            if r is not None:
                key, h, a = r
                totals[key] += 1
                err_h.append(h)
                err_a.append(a)
    return dict(
        pairs=len(ids),
        entry_AB=totals["ab"],
        entry_CD=totals["cd"],
        entry_both=totals["both"],
        outside=totals["both"] - len(err_h),
        compared=len(err_h),
        distance=totals["distance"],
        angle=totals["angle"],
        unresolved=totals["unresolved"],
        median_error_distance=median(err_h) if err_h else "",
        median_error_angle=median(err_a) if err_a else "",
    )


def common_span(entries):
    require(
        len(entries) == 4 and 1 <= min(entries) <= max(entries) <= LIMIT, "four entries"
    )
    return max(0, max(entries) - 1 - min(entries)) / LIMIT


def summarize(frames, table, transitions, path, metric):
    cnt = Counter()
    spans = []
    for group in frames:
        strings = [table[n, path][metric] for n in group]
        singles = strings.count("01")
        cnt[singles] += 1
        if singles == 4:
            starts = [int(table[n, path]["first_" + metric]) for n in group]
            spans.append(common_span(starts))

        def mask(n, word):
            ticks = transitions[n, path, metric]
            require(len(ticks) == len(word) - 1, "transition count")
            state = int(word[0])
            bitmask = (1 << len(q.GRID)) - 1 if state else 0
            for left in ticks:
                # The change first applies at left+1. A fixed point at left stays before.
                bitmask ^= (1 << len(q.GRID)) - (1 << (left // 1024 + 1))
            require((bitmask >> 64) == int(word[-1]), "final state")
            return bitmask

        seen = {mask(n, z) for n, z in zip(group, strings, strict=True)}
        cnt["grid"] += len(seen) > 1
        cnt["end"] += len({z[-1] for z in strings}) > 1
    return dict(
        frames=len(frames),
        mixed_grid=cnt["grid"],
        mixed_end=cnt["end"],
        **{"single_" + str(j): cnt[j] for j in range(5)},
        no_common=sum(s > 0 for s in spans),
        median_span=median(spans) if spans else "",
        p90_span=sorted(spans)[math.ceil(0.9 * len(spans)) - 1] if spans else "",
    )


def collect(data, out):
    labels = {r["trial"]: r for r in rows(data, "labels")}
    table = {(r["trial"], r["path"]): r for r in rows(out, "trials")}
    require(len(labels) == 3840 and len(table) == 38400, "coverage")
    markers = {}
    for r in rows(out, "events"):
        key = r["trial"], r["path"], int(r["left"])
        pair = tuple(int(r[k]) for k in ("pass0", "pass1", "lead0", "lead1"))
        require(markers.setdefault(key, pair) == pair, "simultaneous events")
    require(
        len(markers) == sum(int(x["brackets"]) for x in table.values()), "bracket count"
    )
    flips = defaultdict(list)
    with (out / FILES[0]).open("x", encoding="ascii", newline="") as fp:
        wr = csv.writer(fp, lineterminator="\n")
        wr.writerow(
            ["trial", "path", "left", *(n + str(j) for j in (0, 1) for n in NAMES)]
        )
        for (n, path, k), (a, b, c, d) in markers.items():
            i = int(labels[n]["plane"])
            require(labels[n]["zero"] == "0", "stationary group")
            if a != b:
                flips[n, path, "binary"].append(k)
            if c != d:
                flips[n, path, "leader"].append(k)
            coords = [
                ("" if z is None else format(z, ".8f"))
                for j in (k, k + 1)
                for z in coordinate(i, path, j)
            ]
            wr.writerow([n, path, k, *coords])
    matching, detail = [], []
    for style in q.STYLES:
        ids = [n for n, lab in labels.items() if lab["style"] == style]
        groups = defaultdict(list)
        for n in ids:
            r = labels[n]
            if r["zero"] == "0":
                groups[r["plane"], r["frame"]].append(n)
        require(
            len(groups) == 77 * q.FRAMES[style]
            and all(len(g) == 4 for g in groups.values()),
            "four cells",
        )
        for metric in METRICS:
            matching.append(
                dict(style=style, metric=metric, **match(table, ids, metric))
            )
            for path in q.PATHS:
                rec = summarize(groups.values(), table, flips, path, metric)
                detail.append(dict(style=style, metric=metric, path=path, **rec))
    write_csv(out, FILES[1], matching)
    write_csv(out, FILES[2], detail)
    return len(markers)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    opt = cli.parse_args()
    print(collect(opt.data, opt.out), "brackets")
