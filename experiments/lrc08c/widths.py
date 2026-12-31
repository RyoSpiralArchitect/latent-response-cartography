"""Cross-precision comparisons for LRC-08C, separate from the primary tests."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import batched
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_c as c
from plan_c import q, require, WIDTHS
from primary import write_csv, KEYS
from readings import lines, panel
from transitions import Pair

FILES = ("precision.csv", "endpoints.csv", "drop66.csv")


def pair(values, lab):
    a, b, p, n, j = values
    r = Pair(float(a), float(b), int(p), int(n), float(j))
    r.valid(lab.X, lab.Y)
    return r


def reference(rows, lab, *coord):
    row = next(rows, None)
    require(
        row is not None
        and len(row) == len(coord) + 5
        and row[: len(coord)] == list(map(str, coord)),
        "reference coordinate",
    )
    return pair(row[len(coord) :], lab)


def endpoint(books, lab, path, a, b):
    for key in [(lab.style, path), (lab.style, "all"), ("all", "all")]:
        d = books[key]
        d["pairs"] += 1
        d["max_abs_L"] = max(d["max_abs_L"], abs(a.pos - b.pos), abs(a.neg - b.neg))
        d["max_abs_JS"] = max(d["max_abs_JS"], abs(a.js - b.js))
        u, v = a.state(), b.state()
        d["binary_changed"] += sum(u[i] != v[i] for i in [0, 1])
        d["leader_changed"] += sum(u[i] != v[i] for i in [2, 3])


def count(books, lab, path, k, obs, legacy, width):
    lo, hi = c.bounds(k, width)
    a, b = obs[k].state(), obs[k + 1].state()
    x, y = obs[lo].state(), obs[hi].state()
    r, s = legacy[0].state(), legacy[1].state()
    for j in range(4):
        if a[j] == b[j]:
            continue
        same = x[j] == a[j] and y[j] == b[j]
        ok = r[j] == x[j] and s[j] == y[j]
        kind = "binary" if j < 2 else "leader"
        for style, route in (
            (lab.style, path),
            (lab.style, "all"),
            ("all", path),
            ("all", "all"),
        ):
            d = books[style, route, kind, width]
            d["changed"] += 1
            d["eligible"] += same
            d["agreed"] += same and ok
            d["different"] += same and not ok
            d["different_fp64_ends"] += not same


def drop_one(out):
    sums = defaultdict(Counter)
    with lines(out, "groups.csv") as fp:
        for r in csv.DictReader(fp):
            if r["plane"] == "66":
                continue
            v = sums[r["style"]]
            v["groups"] += 1
            for key in ["denominator", *KEYS]:
                v[key] += int(r[key])
    result = []
    with lines(out, "effects.csv") as fp:
        for r in csv.DictReader(fp):
            name, key = r["style"], r["contrast"]
            v = sums[name]
            require(v["groups"] == 95, "omitted group")
            result.append(
                dict(
                    style=name,
                    contrast=key,
                    groups=95,
                    numerator=v[key],
                    denominator=v["denominator"],
                    estimate=v[key] / v["denominator"],
                    all_96=r["estimate"],
                )
            )
    require(len(result) == 18, "contrasts")
    write_csv(out, FILES[2], result)


def derive(data, out):
    info = json.loads((data / "run.json").read_bytes())
    require(
        info["experiment"] == "LRC-08C"
        and info["attention_softmax"] == "float64"
        and info["reference_softmax"] == "float32",
        "precision labels",
    )
    n = 0
    by_width = defaultdict(Counter)
    comparisons = defaultdict(Counter)
    with lines(data, "widths.csv") as checks, lines(data, "bridge.csv") as prior:
        wr, br = csv.reader(checks), csv.reader(prior)
        require(
            tuple(next(wr)) == c.WIDTH_HEADER and tuple(next(br)) == ("path", *q.RAW),
            "reference headers",
        )
        for frame in batched(panel(data), 4):
            for lab, observed, _ in frame:
                if lab.style == "hold":
                    continue
                for path in q.PATHS:
                    if path not in q.LOOKUP:
                        continue
                    for k in (0, q.LIMIT):
                        endpoint(
                            comparisons,
                            lab,
                            path,
                            observed[path][k],
                            reference(br, lab, path, lab.trial, k),
                        )
            for split in (False, True):
                for lab, observed, brackets in frame:
                    for path, sites in brackets.items():
                        if (path == "split") != split:
                            continue
                        obs = observed[path]
                        for k in sites:
                            n += 1
                            for w in WIDTHS:
                                vals = []
                                for tick in c.bounds(k, w):
                                    vals.append(
                                        reference(wr, lab, lab.trial, path, k, w, tick)
                                    )
                                count(by_width, lab, path, k, obs, vals, w)
        require(
            next(br, None) is None and next(wr, None) is None, "trailing references"
        )
    require(
        n == info["brackets"]
        and n * 16 == info["width_prompts"]
        and comparisons["all", "all"]["pairs"] == 43008,
        "precision coverage",
    )
    expected = (
        c.extra_cost(info["refinements"], n)
        + c.BASE_INPUTS
        + c.BRIDGE
        + 2 * info["direct_prompts"]
    )
    require(
        expected == info["total_prompts"] <= q.MAX_Q
        and expected - info["width_prompts"] - c.BRIDGE == info["primary_prompts"],
        "precision budget",
    )
    with lines(out, "switches.csv") as fp:
        for r in csv.DictReader(fp):
            for kind in ("binary", "leader"):
                for w in WIDTHS:
                    v = by_width[r["style"], r["path"], kind, w]
                    require(
                        int(r[kind])
                        == v["changed"]
                        == v["eligible"] + v["different_fp64_ends"]
                        and v["agreed"] + v["different"] == v["eligible"],
                        "change accounting",
                    )
    names = "changed eligible agreed different different_fp64_ends".split()
    output = [
        dict(
            style=s,
            path=p,
            metric=k,
            width=w,
            **{x: by_width[s, p, k, w][x] for x in names},
        )
        for s in (*q.STYLES, "all")
        for p in (*q.PATHS, "all")
        for k in ("binary", "leader")
        for w in WIDTHS
    ]
    write_csv(out, FILES[0], output)
    write_csv(
        out,
        FILES[1],
        [dict(style=s, path=p, **v) for (s, p), v in sorted(comparisons.items())],
    )
    drop_one(out)
    return n


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    opt = cli.parse_args()
    print(derive(opt.data, opt.out), "precision comparisons at each width")
