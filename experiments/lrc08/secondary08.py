"""Descriptive polar controls, fixed-midpoint profiles and three earlier trials."""

import argparse
import itertools
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan08 as a
from plan08 import old, require
import audit08
import score07
from stats06 import ratios

FILES = ("polar.csv", "profiles.csv", "examples.csv")


def comparisons():
    bank = {(q.ray, q.scale): q.name for q in a.GRID if q.ray}
    scales = ("low", "unit", "high")
    # Change length at fixed angle, then angle at fixed length.
    for angle in a.PRIMARY:
        for i, j in itertools.combinations(scales, 2):
            yield "length", angle, bank[angle, i], bank[angle, j]
    for scale in scales:
        for i, j in itertools.combinations("ACBD", 2):
            yield "angle", scale, bank[i, scale], bank[j, scale]


def counts(stack, style, scale, name):
    x = stack[style, "map", "read", name]
    y = stack[style, "map", "turn", name]
    return [u - v if scale == "minus_turn" else u for u, v in zip(x, y, strict=True)]


def readout(stack, style, scale):
    vals = {q.name: counts(stack, style, scale, q.name) for q in a.GRID}
    tests = list(comparisons())
    profiles = [
        q
        for mid in (a.M0, a.M1)
        for q in sorted((x for x in a.GRID if x.m == mid), key=lambda q: q.h)
    ]
    require(len(profiles) == 10 and len(tests) == 30, "geometry coverage")
    keys = [f"{i}>{j}" for _, _, i, j in tests] + [q.name for q in profiles]
    rows = [
        [
            32,
            *[vals[j][n] - vals[i][n] for _, _, i, j in tests],
            *[vals[q.name][n] for q in profiles],
        ]
        for n in a.GROUPS
    ]
    estimates = ratios(rows, keys, a.SEED, a.DRAW_COUNT)["estimates"]

    def fmt(k):
        x = estimates[k]
        return dict(
            numerator=x["count"],
            denominator=3072,
            estimate=x["estimate"],
            ci_low=x["ci95"][0],
            ci_high=x["ci95"][1],
        )

    head = dict(style=style, scale=scale)
    polar = [
        dict(**head, change=change, fixed=fixed, start=i, end=j, **fmt(f"{i}>{j}"))
        for change, fixed, i, j in tests
    ]
    sweep = [
        dict(**head, setting=q.name, midpoint=q.m, distance=2 * q.h, **fmt(q.name))
        for q in profiles
    ]
    return polar, sweep


def previous_cases(src):
    cases = json.loads((old.HERE / "audit/cases.json").read_bytes())
    match = {v["modes"]["small"]["trial"]: k for k, v in cases.items()}
    info = {
        int(z["trial"]): z
        for z in audit08.rows(src, "labels")
        if int(z["trial"]) in match
    }
    out = []
    for z in audit08.rows(src, "output"):
        t = int(z["trial"])
        if t not in match:
            continue
        condition, method = z["method"].rsplit("_", 1)
        if condition not in a.PRIMARY:
            continue
        row = info[t]
        prior = cases[match[t]]
        require(
            row["style"] == "short"
            and row["arm"] == "map"
            and all(int(row[k]) == prior[k] for k in ("plane", "frame", "m", "o")),
            "case identity",
        )
        s = int(row["polarity"])
        pair = [row["X"], row["Y"]][::s]
        x, y = float(z["lo_p"]), float(z["lo_n"])
        out.append(
            dict(
                example=match[t],
                trial=t,
                method=method,
                setting=condition,
                X=row["X"],
                Y=row["Y"],
                expected_p=pair[0],
                expected_n=pair[1],
                lo_p=x,
                lo_n=y,
                g=s * (x - y) / 2,
                b=(x + y) / 2,
                top_p=z["top_p"],
                top_n=z["top_n"],
            )
        )
    require(len(out) == 3 * 4 * 2, "case coverage")
    return out


def generate(src, out, stack):
    out.mkdir(exist_ok=True, parents=True)
    polar, profile = [], []
    for style, scale in itertools.product(a.STYLES, ("read", "minus_turn")):
        x, y = readout(stack, style, scale)
        polar.extend(x)
        profile.extend(y)
    for name, rows in zip(FILES, (polar, profile, previous_cases(src)), strict=True):
        score07.write(out / name, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    generate(args.data, args.out, audit08.recount(args.data))
