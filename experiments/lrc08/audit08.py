"""An independent check of raw answers, signed contrasts and simultaneous limits.

No project modules. Rebuild the recorded group assignment from label columns,
count actual token IDs and use integer contrast weights and an independent sampler.
"""

import argparse
import csv
import gzip
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import itertools
import json
import math
from pathlib import Path
import random

HERE = Path(__file__).resolve().parent
STYLES = ("short", "fresh", "padded")
KINDS = ("read", "minus_turn", "minus_split")
# Coefficients applied to counts in A,B,C,D order.
WEIGHTS = {
    "distance_outer": (-1, 1, 0, 0),
    "distance_inner": (0, 0, -1, 1),
    "midpoint_near": (-1, 0, 1, 0),
    "midpoint_far": (0, -1, 0, 1),
    "interaction": (1, -1, -1, 1),
    "advantage": (0, 1, -1, 0),
    "total": (-1, 0, 0, 1),
    "distance_share": (-0.5, 0.5, -0.5, 0.5),
    "midpoint_share": (-0.5, -0.5, 0.5, 0.5),
}


def ensure(ok, why):
    if not ok:
        raise ValueError(why)


def rows(path, name):
    f = path / (name + ".csv")
    op = (
        f.open("rt", encoding="ascii", newline="")
        if f.exists()
        else gzip.open(str(f) + ".gz", "rt", encoding="ascii", newline="")
    )
    with op as stream:
        yield from csv.DictReader(stream)


@lru_cache(maxsize=192)
def split_order(number):
    # Independent reconstruction of the sign schedule in plan05.design.
    return sorted(
        range(4),
        key=lambda j: hashlib.sha256(
            f"2026122705/{number}/0/split/{j}".encode("ascii")
        ).digest(),
    )


def polarity(x):
    direction = int(x["m"]) * int(x["o"])
    if x["arm"] == "split":
        plane = int(x["plane"]) + (73000 if x["style"] == "fresh" else 72000)
        if split_order(plane)[int(x["frame"])] >= 2:
            direction *= -1
    ensure(direction == int(x["polarity"]), "wrong answer")
    return direction


def recount(path):
    labels = {row["trial"]: row for row in rows(path, "labels")}
    ensure(len(labels) == 9216, "label count")
    pairs = defaultdict(Counter)
    stack = defaultdict(lambda: [0] * 96)
    seen = set()
    for row in rows(path, "output"):
        trial, op = row["trial"], row["method"]
        ensure((trial, op) not in seen, "duplicate key")
        seen.add((trial, op))
        z = labels[trial]
        g = int(z["plane"])
        q, method = op.rsplit("_", 1)
        key = z["style"], z["arm"], method, q
        x, y = int(z["X"]), int(z["Y"])
        truth = (x, y) if polarity(z) == 1 else (y, x)
        scores = float(row["lo_p"]), float(row["lo_n"])
        picked = tuple(x if v > 0 else y if v < 0 else -1 for v in scores)
        top = int(row["top_p"]), int(row["top_n"])
        right = sum(a == b for a, b in zip(picked, truth, strict=True))
        stack[key][g] += right
        dst = pairs[key]
        dst["pairs"] += 1
        dst["binary"] += right
        dst["leader"] += sum(a == b for a, b in zip(top, truth, strict=True))
        for field, used in (("both", picked), ("both_top", top)):
            dst[field] += int(used == truth)
        dst["top_reverse"] += int(top == truth[::-1])
        dst["reverse"] += int(picked == truth[::-1])
        dst["silent"] += int(top[0] == top[1] and picked[0] == picked[1])
        gap = scores[0] - scores[1] if truth[0] == x else scores[1] - scores[0]
        dst["hit"] += int(gap > 2e-7)
        dst["tie"] += int(abs(gap) <= 2e-7)
    ensure(len(seen) == 331776 and len(pairs) == 216, "coverage")
    for row in rows(path, "summary"):
        result = pairs.pop((row["style"], row["arm"], row["method"], row["setting"]))
        ensure(
            result["pairs"] == 1536
            and all(int(row[k]) == v for k, v in result.items()),
            "count discrepancy",
        )
    ensure(not pairs, "missing conditions")
    return stack


def estimates(stack):
    result = {}
    for style, scale in itertools.product(STYLES, KINDS):
        baseline = {
            "read": None,
            "minus_turn": ("map", "turn"),
            "minus_split": ("split", "read"),
        }[scale]
        cells = []
        for q in "ABCD":
            vals = stack[style, "map", "read", q]
            control = stack[style, *baseline, q] if baseline else [0] * 96
            cells.append([n - m for n, m in zip(vals, control, strict=True)])
        for name, w in WEIGHTS.items():
            result[style, scale, name] = [
                sum(x * y for x, y in zip(group, w, strict=True))
                for group in zip(*cells, strict=True)
            ]
    return result


def compare(path, stack):
    fx = estimates(stack)
    primary = set(itertools.product(STYLES[:2], KINDS[:2], list(WEIGHTS)[:6]))
    records = {
        (r["style"], r["scale"], r["contrast"]): r for r in rows(path, "effects")
    }
    ensure(records.keys() == fx.keys(), "effect inventory")
    for key, v in fx.items():
        r = records[key]
        ensure(
            int(r["denominator"]) == 3072
            and sum(v) == float(r["numerator"])
            and sum(v) / 3072 == float(r["estimate"]),
            "non-matching effect",
        )
    # Use the sum-of-squares formula and draw indices via random() directly.
    cols = sorted(primary)
    totals = [sum(fx[k]) for k in cols]
    sd = [math.sqrt(sum(x * x for x in fx[k]) - sum(fx[k]) ** 2 / 96) for k in cols]
    draws = 20000
    rng = random.Random(208080000)
    maxima = []
    margins = [[] for _ in cols]
    matrix = list(zip(*(fx[k] for k in cols), strict=True))
    for _ in range(draws):
        sample = [matrix[int(96 * rng.random())] for _ in range(96)]
        largest = 0.0
        for j, values in enumerate(zip(*sample, strict=True)):
            v = sum(values)
            margins[j].append(v)
            if sd[j]:
                largest = max(largest, abs(v - totals[j]) / sd[j])
        maxima.append(largest)
    multiplier = sorted(maxima)[18999]
    decision = json.loads((path / "decision.json").read_bytes())
    ensure(abs(decision["max_multiplier"] - multiplier) <= 1e-12, "family limit")
    error = 0.0
    for j, key in enumerate(cols):
        r = records[key]
        sample = sorted(margins[j])
        for column, estimate in (
            ("sim_low", totals[j] - multiplier * sd[j]),
            ("sim_high", totals[j] + multiplier * sd[j]),
            ("ci_low", sample[500]),
            ("ci_high", sample[19499]),
            ("se", sd[j]),
        ):
            error = max(error, abs(float(r[column]) - estimate / 3072))
    ensure(error < 1e-12, "interval discrepancy")
    return error


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", nargs="?", type=Path, default=HERE / "data")
    args = cli.parse_args()
    print(
        "Independent verification, 331776 pairs, 24 simultaneous intervals, max error",
        compare(args.data, recount(args.data)),
    )
