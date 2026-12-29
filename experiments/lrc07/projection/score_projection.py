"""Evaluate the fixed actions with new literal keys. All comparisons share the same groups."""

import argparse
import collections
import itertools
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_projection as plan
from plan_projection import w, h, p, require, sel
import score_words as s
import read06
from stats06 import ratios
import analyze06

RUNNERS = (*s.METHODS, "shifted")
CONTROL = ("blind", "split", "shifted", "inconsistent")
METRICS = ("binary", "top", "rank")
COUNTERS = (
    "binary",
    "binary_reverse",
    "both",
    "reverse",
    "top",
    "top_both",
    "top_reverse",
    "reversed_top",
    "rank",
    "same",
)


def counts(loc, choices, obj, kind, style):
    result = collections.defaultdict(collections.Counter)
    source = sel.reading(loc, kind, sel.TEST)
    for i in w.TEST:
        original = w.design(obj, i)
        for f, cell in itertools.product(range(4, 8), w.CELLS):
            truth = s.labels(original, f, cell, style)
            x, y = original["frames"][f]["names"][:2]
            pairs = []
            for j in range(8):
                row = next(source)
                require(row[:7] == list(map(str, [i, style, f, *cell, j])), "trial")
                lft, rgt = map(float, row[7:9])
                a, b = map(int, row[9:])
                require(
                    0 <= a < 50304
                    and 0 <= b < 50304
                    and math.isfinite(lft)
                    and math.isfinite(rgt),
                    "readout",
                )
                pairs.append((lft, rgt, a, b))
            for method in RUNNERS:
                _, j, orientation = choices[
                    i, style, method if method != "shifted" else "near"
                ]
                if method == "shifted":
                    j = (j + 1) % 8
                score = s.matches(pairs[j], orientation, truth, x, y)
                score["binary_reverse"] = s.matches(
                    pairs[j], -orientation, truth, x, y
                )["binary"]
                rec = result[i, method, cell[0]]
                rec.update(score)
                rec["lists"] += 1
    require(
        next(source, None) is None
        and len(result) == 96 * 2 * 7
        and all(z["lists"] == 16 for z in result.values()),
        "all lists",
    )
    return result


def summarize(kind, grouped):
    for method, arm in itertools.product(RUNNERS, ("map", "split")):
        row = dict(kind=kind, method=method, arm=arm)
        for key in ("lists", *COUNTERS):
            row[key] = sum(grouped[i, method, arm][key] for i in w.TEST)
        yield row


def decision(grouped, recovered, draws=20000):
    results = {}
    for metric in METRICS:
        cols = [metric, *CONTROL]
        if metric in ("binary", "top"):
            cols += ["reverse_order"]
        if metric == "top":
            cols += ["both"]
        values = []
        for i in w.TEST:
            base = grouped[i, "near", "map"]
            refs = [grouped[i, key, "map"] for key in CONTROL[:-1]] + [
                grouped[i, "near", "split"]
            ]
            value = base[metric]
            need = 16 if metric == "rank" else 32
            record = [need, value, *(value - z[metric] for z in refs)]
            if metric == "binary":
                record.append(value - base["binary_reverse"])
            if metric == "top":
                record.extend(
                    [
                        value - base["reversed_top"],
                        2 * (base["top_both"] - base["top_reverse"]),
                    ]
                )
            values.append(record)
        result = ratios(values, cols, plan.SEED, draws)
        tests = dict(recovery=recovered)
        for name, est in result["estimates"].items():
            if name == "both":
                est["count"] //= 2
                est["denominator"] = len(w.TEST) * 16
            if (metric == "binary" and name == "reverse_order") or (
                metric == "top" and name == "top"
            ):
                continue
            tests[name] = est["ci95"][0] > (0.5 if name == metric else 0.0)
        results[metric] = dict(supported=all(tests.values()), gates=tests, **result)
    return results


def contrast(grouped, old, draws=20000):
    before = {
        int(row["group"]): row
        for row in s.rows_csv(old / "groups.csv")
        if row["method"] == "near" and row["arm"] == "map"
    }
    result = {}
    for metric in METRICS:
        rows = []
        for i in w.TEST:
            n = 16 if metric == "rank" else 32
            v = int(before[i][metric])
            lft, rgt = (
                grouped[kind][i, "near", "map"][metric] for kind in plan.METHODS
            )
            rows.append([n, lft - v, rgt - v, lft - rgt])
        result[metric] = ratios(
            rows,
            [
                "projection_minus_original",
                "neighbor_minus_original",
                "projection_minus_neighbor",
            ],
            plan.SEED,
            draws,
        )
    return result


def calculate(loc, out, draws=20000):
    record = json.loads((loc / "run.json").read_bytes())
    for name in plan.RAW:
        require(read06.digest(loc, name) == record["sha256"][name], "raw file")
    obj = w.manifest()
    style = plan.winner()
    previous = w.HERE / "data/apply"
    orig = json.loads((previous / "decision.json").read_bytes())
    require(
        orig["style"] == style
        and orig["selected_sha256"]
        == p.base.digest(plan.CAL)
        == record["selected_sha256"],
        "same held-out selector",
    )
    choices = s.selections(plan.CAL, w.TEST, (style,), obj)
    grouped = {k: counts(loc, choices, obj, k, style) for k in plan.METHODS}
    summary = [row for k in plan.METHODS for row in summarize(k, grouped[k])]
    details = [
        dict(kind=k, group=i, method=method, arm=arm, **z)
        for k in plan.METHODS
        for (i, method, arm), z in grouped[k].items()
    ]
    scores = {k: decision(grouped[k], orig["recovered"], draws) for k in plan.METHODS}
    scores["differences"] = contrast(grouped, previous, draws)
    out.mkdir(exist_ok=True, parents=True)
    analyze06.save(out / "summary.csv", summary)
    analyze06.save(out / "groups.csv", details)
    with (out / "decision.json").open("xb") as fp:
        fp.write(h.d.encode(scores))
    return scores


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("raw", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    res = calculate(args.raw, args.out)
    print(
        {
            k: {metric: res[k][metric]["supported"] for metric in METRICS}
            for k in plan.METHODS
        }
    )
