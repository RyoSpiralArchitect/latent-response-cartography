"""Recount decisions with actual token IDs and audit refinement without project imports."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import groupby, pairwise
import json
import math
from pathlib import Path
from random import Random

STYLES = ("short", "fresh", "hold")
ROUTES = ("AB", "CD", "BD", "AC", "ray", "arc", "turn", "split", "aim", "sham")
NAMES = (
    "angle_binary",
    "angle_leader",
    "aim_binary",
    "aim_leader",
    "use_turn",
    "use_split",
)
GRID = range(0, 65537, 1024)


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def rows(root, name, dicts=True):
    path = root / (name + ".csv")
    if path.is_file():
        stream = path.open(encoding="ascii", newline="")
    else:
        stream = gzip.open(str(path) + ".gz", "rt", encoding="ascii", newline="")
    with stream:
        if dicts:
            yield from csv.DictReader(stream)
        else:
            reader = csv.reader(stream)
            next(reader)
            yield from reader


def by_trial(root, path):
    for trial, g in groupby(rows(root, path, False), key=lambda r: r[0]):
        yield trial, list(g)


def recover(values, x, y, goal, step):
    """Use token identities for both decision types. Recursively rebuild every leaf."""

    def token(lo):
        return x if lo > 0 else y if lo < 0 else -1

    state = {}
    for _, k, a, b, u, v, _ in values:
        state[int(k)] = (token(float(a)), token(float(b)), int(u), int(v))
    seen = set()
    edges = []

    def visit(i, j):
        seen.update((i, j))
        if state[i] == state[j]:
            return
        if j == i + 1:
            edges.append(i)
            return
        h = (i + j) // 2
        visit(i, h)
        visit(h, j)

    for begin in range(0, 65536, step):
        visit(begin, begin + step)
    check(len(seen) == len(values) and seen == state.keys(), "reconstructed tree")
    check(
        edges == [k for k, u in pairwise(state) if state[k] != state[u]],
        "changed state",
    )
    result = []
    for offset in (0, 2):
        flags = [(k, v[offset : offset + 2] == goal) for k, v in state.items()]
        code = "".join("1" if flag else "0" for flag, _ in groupby(f for _, f in flags))
        entry = next((k for k, v in flags if v), -1)
        leave = next((k for k, v in flags if entry >= 0 and k > entry and not v), -1)
        result.append((code, entry, leave))
    return state, edges, result


def goal_for(lab, path):
    sign = int(lab["m"]) * int(lab["o"])
    check(sign == int(lab["polarity"]), "mapping polarity")
    if path == "split":
        sign = int(lab["split_sign"])
        if lab["style"] == "hold":
            check(
                sign == int(lab["polarity"]) * (-1) ** int(lab["frame"]),
                "held split polarity",
            )
    pair = int(lab["X"]), int(lab["Y"])
    return pair if sign > 0 else pair[::-1]


def contrast(lab, points):
    """Return exact numerators before either form of sample-size normalization."""
    terms = []
    for offset in (0, 2):
        # Difference in agreement, opposite subtraction order from mismatch counts.
        terms.append(
            sum(
                int(points["AB"][k][j] == points["ray"][k][j])
                - int(points["AB"][k][j] == points["CD"][k][j])
                for k in GRID
                for j in (offset, offset + 1)
            )
        )
    goal = goal_for(lab, "aim")
    for offset in (0, 2):
        vals = [
            int(points[path][k][offset : offset + 2] == goal)
            for path in ("aim", "sham")
            for k in (16384, 49152)
        ]
        terms.append(130 * (-vals[0] + vals[1] + vals[2] - vals[3]))
    rates = {}
    for path in ("arc", "turn", "split"):
        goal = goal_for(lab, path)
        rates[path] = [int(points[path][k][2:] == goal) for k in GRID]
    for control in ("turn", "split"):
        delta = [a - b for a, b in zip(rates["arc"], rates[control], strict=True)]
        terms.append(2 * (sum(delta[1:]) - 64 * delta[0]))
    return terms


def independent_grid(data, out):
    inputs = {path: by_trial(data, path) for path in ROUTES}
    records = rows(out, "trials")
    events = rows(out, "events")
    group = defaultdict(lambda: [0] * 6)
    count = Counter()
    num = observations = brackets = flips = 0
    for lab in rows(data, "labels"):
        raw = {}
        n, s, i = lab["trial"], lab["style"], int(lab["plane"])
        x, y = int(lab["X"]), int(lab["Y"])
        for path, stream in inputs.items():
            idx, z = next(stream)
            check(n == idx, "trial mismatch")
            deep = (
                path == "arc" and int(lab["frame"]) == 0 and int(lab["cell"]) == i % 4
            ) or (
                path in ("AB", "CD", "BD", "AC", "arc")
                and (lab["focus"] in ("B", "D") or int(n) in (1987, 3589, 4346))
            )
            state, edges, bits = recover(
                z, x, y, goal_for(lab, path), 128 if deep else 1024
            )
            r = next(records)
            check(
                (r["trial"], r["path"], int(r["brackets"]), int(r["points"]))
                == (n, path, len(edges), len(z)),
                "trace identity",
            )
            for j, metric in enumerate(("binary", "leader")):
                check(
                    bits[j]
                    == (
                        r[metric],
                        int(r["first_" + metric]),
                        int(r["leave_" + metric]),
                    ),
                    "episode",
                )
            for k in edges:
                a, b = state[k], state[k + 1]
                for h in range(2):
                    if a[h::2] == b[h::2]:
                        continue
                    rec = next(events)
                    check(
                        (rec["trial"], rec["path"], int(rec["left"]), int(rec["side"]))
                        == (n, path, k, h),
                        "event coordinate",
                    )
                    check(
                        (int(rec["top0"]), int(rec["top1"])) == (a[h + 2], b[h + 2]),
                        "event leaders",
                    )
                    flags = tuple(
                        1 if v == x else -1 if v == y else 0 for v in (a[h], b[h])
                    )
                    check(
                        flags == (int(rec["sign0"]), int(rec["sign1"])), "event signs"
                    )
                    flips += 1
            brackets += len(edges)
            observations += len(state)
            raw[path] = state
        t = contrast(lab, raw)
        count[i, s] += 1
        for j, v in enumerate(t):
            group[i, s][j] += v
        num += 1
    check(
        all(next(it, None) is None for it in (*inputs.values(), records, events)),
        "trailing data",
    )
    meta = json.loads((data / "run.json").read_bytes())
    check(
        num == 3840 and brackets == meta["brackets"] and observations == meta["pairs"],
        "totals",
    )
    recorded = list(rows(out, "groups"))
    check(len(recorded) == len(group) == 288, "group coverage")
    for r in recorded:
        i, s = int(r["plane"]), r["style"]
        check(count[i, s] == int(r["pairs"]) == (8 if s == "hold" else 16), "counts")
        check(
            group[i, s] == [int(r[key]) for key in NAMES]
            and int(r["denominator"]) == 130 * count[i, s],
            "group contrasts",
        )
    return group, dict(
        trials=num, pairs=observations, brackets=brackets, changed_sides=flips
    )


def intervals(group, draws=20000):
    """Index by direct uniforms and use the second moment for the variance."""
    columns = [
        [group[i, s][j] * (2 if s == "hold" else 1) for i in range(96)]
        for s in STYLES
        for j in range(6)
    ]
    denom = 96 * 16 * 130
    sums = [sum(col) for col in columns]
    scales = [
        math.sqrt(sum(v * v for v in col) - total**2 / 96)
        for col, total in zip(columns, sums, strict=True)
    ]
    rng = Random(208082000)
    maxima = []
    samples = [[] for _ in columns]
    for _ in range(draws):
        pick = [int(rng.random() * 96) for _ in range(96)]
        largest = 0.0
        for j, col in enumerate(columns):
            raw = sum(col[k] for k in pick)
            if scales[j]:
                largest = max(largest, abs(raw - sums[j]) / scales[j])
            samples[j].append(raw / denom)
        maxima.append(largest)
    mult = sorted(maxima)[math.ceil(0.95 * draws) - 1]
    result = {}
    for j, z in enumerate(samples):
        z.sort()
        eps = mult * (scales[j] / denom)
        mean = sums[j] / denom
        result[STYLES[j // 6], NAMES[j % 6]] = (
            mean,
            scales[j] / denom,
            z[draws // 40],
            z[-1 - draws // 40],
            mean - eps,
            mean + eps,
        )
    return mult, result


def audit(data, out):
    group, counts = independent_grid(data, out)
    critical, expected = intervals(group)
    rows18 = list(rows(out, "effects"))
    check(len(rows18) == 18, "family")
    errors = []
    for row in rows18:
        values = expected.pop((row["style"], row["contrast"]))
        actual = [
            float(row[k])
            for k in ("estimate", "se", "ci_low", "ci_high", "sim_low", "sim_high")
        ]
        errors.extend(abs(x - y) for x, y in zip(actual, values, strict=True))
    verdict = json.loads((out / "decision.json").read_bytes())
    errors.append(abs(critical - verdict["max_multiplier"]))
    check(all(x <= 1e-12 for x in errors) and not expected, "bootstrap drift")
    for key in ("angle", "aim", "use"):
        block = [r for r in rows18 if r["contrast"].startswith(key + "_")]
        direction = "withheld"
        if all(float(row["se"]) != 0 for row in block):
            if min(float(row["sim_low"]) for row in block) > 0:
                direction = "positive"
            elif max(float(row["sim_high"]) for row in block) < 0:
                direction = "negative"
        check(verdict["decision"][key] == direction, "decision")
    return dict(**counts, max_error=max(errors))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    opt = cli.parse_args()
    print(audit(opt.data, opt.out))
