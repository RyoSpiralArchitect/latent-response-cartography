"""Second reading of LRC-05. Recover polarity from the demonstration slots.

Shares the frozen input builder, not the primary parser, sign, strength, bootstrap or
classification functions. Reads both banks from the raw archive once.
"""

import argparse
import csv
import gzip
import json
import math
import random
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan05 as plan
from plan05 import require

AXIS = ("u", "w")
SIGNS = {"u": (1, -1, -1, 1, 1, 0, -1, 0), "w": (1, 1, -1, -1, 0, 1, 0, -1)}
CUES = {"u": (-5, -7), "w": (-6, -8)}
EDGES = [(0, 1, "u"), (2, 3, "u"), (0, 3, "w"), (1, 2, "w")]
GAPS = (1, 4)


def csv_rows(file):
    with file.open(encoding="ascii", newline="") as src:
        yield from csv.DictReader(src)


def source(folder, name):
    x = folder / (name + ".csv")
    with (
        x.open(encoding="ascii", newline="")
        if x.exists()
        else gzip.open(
            folder / (name + ".csv.gz"), "rt", encoding="ascii", newline=""
        ) as src
    ):
        yield from csv.DictReader(src)


def verify_close(x, y, key):
    require(math.isclose(float(x), float(y), abs_tol=1e-11, rel_tol=1e-11), key)


def polarity(fr, axis, arm, m, o):
    shown = plan.templates(fr, axis, arm, m, o)
    x, y, _ = fr["names"]
    answers = defaultdict(list)
    for k, j in zip(shown[2::8], shown[5::8], strict=True):
        require(j in (x, y), "unknown example answer")
        if k < 0:
            answers[k].append(1 if j == x else -1)
    result = {}
    if arm == "flat":
        # Index 1 is the first non-distractor. Read actual orientation from its key.
        first = fr["order"][0]
        observed = -5 - shown[10]
        order = 1 if first == observed else -1
        require(observed == first or observed == first ^ 2, "anchor order")
        for a, (positive, negative) in CUES.items():
            require(
                len(set(answers[positive] + answers[negative])) == 1, "constant answers"
            )
            result[a] = order * answers[positive][0]
    else:
        pos, neg = CUES[axis]
        z = answers[pos][0]
        if arm == "map":
            require(answers[pos] == [z, z] and answers[neg] == [-z, -z], "cue map")
            result[axis] = z
        else:
            require(
                arm == "split" and answers[pos] == [z, -z] and answers[neg] == [-z, z],
                "split cue",
            )
            result[axis] = z * fr["split_sign"]
    return result


def reconstruct(i, stimuli, streams):
    values = defaultdict(list)
    counts = defaultdict(list)
    for f in range(8):
        fr = stimuli[8 * i + f]
        x, y, _ = fr["names"]
        coeff = {}
        for _ in range(320):
            r = next(streams[f // 4])
            q, v = int(r["gap"]), int(r["point"])
            require((int(r["plane"]), int(r["frame"])) == (i, f), "frame mismatch")
            axis, arm, m, o = r["axis"], r["arm"], int(r["m"]), int(r["o"])
            key = (axis, arm, m, o)
            if key not in coeff:
                coeff[key] = polarity(fr, *key)
            for a, k in coeff[key].items():
                values[f, q, a, v, arm].append(float(r["lo"]) * k)
                if arm == "map" and SIGNS[a][v]:
                    target = k * SIGNS[a][v]
                    top = int(r["top"])
                    counts[f, q, a, v].append(
                        (target * float(r["lo"]) > 0, top == (x if target > 0 else y))
                    )
        require(len(coeff) == 20, "lists")
    require(
        len(values) == 8 * 2 * 2 * 8 * 3 and all(len(r) == 4 for r in values.values()),
        "contrast coverage",
    )
    return {k: math.fsum(t) / 4 for k, t in values.items()}, counts


def one_point(data, four, q, a, v):
    t = [data[j, q, a, v, "map"] for j in four]
    z = median(t)
    state = 1 if z > 0 else -1
    control = max(
        median(abs(data[j, q, a, v, name]) for j in four) for name in ("split", "flat")
    )
    ok = abs(z) >= 0.10 and abs(z) > control and sum(w * state < 0.05 for w in t) <= 1
    return (state if ok else 0), abs(z)


def classify(data, q, a, left, right, drop=None):
    banks = [[f for f in group if f != drop] for group in (range(4), range(4, 8))]
    pairs = []
    for group in banks:
        (s, x), (t, y) = [one_point(data, group, q, a, j) for j in (left, right)]
        pairs.append((s, t, x, y))

    def valid(pair):
        s, t, x, y = pair
        return s != 0 and t != 0 and y / 2 <= x <= 2 * y

    first, second = pairs
    candidate = first[0] * first[1] if valid(first) else 0
    same = first[:2] == second[:2] and all(
        b / 2 <= a <= b * 2 for a, b in zip(first[2:], second[2:], strict=True)
    )
    return candidate, first[:2] if candidate and valid(second) and same else None


def assignment(data, q, frames):
    results = []
    for a, f in product(AXIS, frames):
        t, n, b = [
            math.fsum(SIGNS[a][v] * data[f, q, a, v, kind] for v in range(4)) / 4
            for kind in ("map", "split", "flat")
        ]
        results.append((t, n, b, t - max(abs(n), abs(b))))
    return [math.fsum(v) / 8 for v in zip(*results, strict=True)]


def gate_report(bank_values, out):
    draws = random.Random(2705).choices(range(96), k=20000 * 96)
    success = {1: True, 4: True}
    report = {
        (int(r["q"]), r["bank"], r["measure"]): r for r in csv_rows(out / "gates.csv")
    }
    for q, b in product(GAPS, ("A", "B")):
        for j, metric in enumerate(("map", "split", "flat", "D")):
            vals = [r[j] for r in bank_values[q, b]]
            require(len(vals) == 96, "96 clusters")
            means = sorted(
                math.fsum(map(vals.__getitem__, draws[m : m + 96])) / 96
                for m in range(0, len(draws), 96)
            )
            row = report.pop((q, b, metric))
            for k, v in (
                ("mean", math.fsum(vals) / 96),
                ("low", means[499]),
                ("high", means[19499]),
            ):
                verify_close(row[k], v, "resampling " + k)
            if metric in ("map", "D") and means[499] <= 0:
                success[q] = False
    require(not report, "extra interval")
    return success


def verify_case(i, q, a, x, y, direction, solo, data, r):
    left, right = solo[i, x], solo[i, y]
    eligible = all(
        2 <= int(v["top"]) < 50277 and float(v["margin"]) >= 0.1 for v in (left, right)
    )
    same = left["top"] == right["top"]
    near = float(left[direction + "_js_pair"]) <= 0.05
    label = (
        "uncertain"
        if not eligible
        else "different"
        if not same
        else "near"
        if near
        else "far"
    )
    require(r["word"] == label, "surface")
    target = 1 if label == "different" else -1 if label == "near" else None
    initial, full = classify(data, q, a, x, y)
    code = full[0] * full[1] if full else 0
    passed = "".join(
        str(int(full is not None and classify(data, q, a, x, y, d)[1] == full))
        for d in range(8)
    )
    follows = full == (SIGNS[a][x], SIGNS[a][y])
    require(
        str(r["leave_one"]) == passed and int(r["oriented"]) == int(follows),
        "deletions or orientation",
    )
    expected = (
        initial == target,
        code == target,
        code == target and passed == "11111111",
    )
    require(
        tuple(int(r[k]) for k in ("candidate", "case", "retained")) == expected,
        "endpoint labels",
    )
    require(
        {"same": 1, "opposite": -1}.get(r["replicated"], 0) == code, "signed relation"
    )
    return label, expected, code, follows, passed == "11111111"


def run(folder, out):
    stimuli = plan.manifest()["frames"]
    solo = {
        (int(r["plane"]), int(r["point"])): r
        for r in source(folder, "solo")
        if r["bos"] == "0"
    }
    bank_values = defaultdict(list)
    panel = [source(folder, "panel_" + b) for b in ("A", "B")]
    reported = {
        (int(r["plane"]), int(r["q"]), r["axis"], int(r["left"]), int(r["right"])): r
        for r in csv_rows(out / "pairs.csv")
    }
    responses = iter(csv_rows(out / "responses.csv"))
    checks = defaultdict(list)
    cross = defaultdict(list)
    for i in range(96):
        data, counts = reconstruct(i, stimuli, panel)
        verified = set()
        for _ in range(256):
            row = next(responses)
            key = (int(row["frame"]), int(row["q"]), row["axis"], int(row["point"]))
            require(int(row["plane"]) == i and key not in verified, "response key")
            verified.add(key)
            for k in ("map", "split", "flat"):
                verify_close(row[k], data[*key, k], "F")
            for j, k in enumerate(("binary", "tops")):
                if key in counts:
                    require(
                        int(row[k]) == sum(t[j] for t in counts[key]), "map choices"
                    )
                else:
                    require(row[k] == "", "neutral axis")
        for q in GAPS:
            bank_values[q, "A"].append(assignment(data, q, range(4)))
            bank_values[q, "B"].append(assignment(data, q, range(4, 8)))
            for x, y, direction in EDGES:
                coords = []
                for a in AXIS:
                    r = reported.pop((i, q, a, x, y))
                    label, expected, code, follows, robust = verify_case(
                        i, q, a, x, y, direction, solo, data, r
                    )
                    checks[q, label].append((i, *expected))
                    coords.append((code, follows, robust))
                (u_sign, u, s), (w_sign, w, t) = coords
                cross[q].append(
                    (
                        i,
                        u_sign * w_sign != 0,
                        u_sign * w_sign == -1,
                        u and w,
                        u and w and s and t,
                    )
                )
    require(
        not reported
        and next(responses, None) is None
        and all(next(it, None) is None for it in panel),
        "unused rows",
    )
    passed = gate_report(bank_values, out)
    result = json.loads((out / "decision.json").read_bytes())
    for q in GAPS:
        target = result[str(q)]
        require(target["assignment_gate"] == passed[q], "gate")
        for label, h in (("different", "h1"), ("near", "h2")):
            entries = checks[q, label]
            require(
                target[h]["units"] == len(entries) == 2 * target[h]["word_edges"],
                "word counts",
            )
            for j, field in enumerate(("candidate", "case", "retained"), 1):
                ids = [r[0] for r in entries if r[j]]
                require(
                    len(ids) == target[h][field]
                    and len(set(ids)) == target[h]["planes"][field],
                    "case count",
                )
            kept = sorted({r[0] for r in entries if r[3]})
            require(
                target[h]["retained_planes"] == kept
                and target[h]["support"] == (passed[q] and len(kept) >= 10),
                "support",
            )
        for j, key in enumerate(("both", "change", "oriented", "oriented_robust"), 1):
            ids = [r[0] for r in cross[q] if r[j]]
            require(
                target["cross"][key] == dict(edges=len(ids), planes=len(set(ids))),
                "axis contrast",
            )
    print(
        "Physical cue signs, 24,576 point responses, resampling bounds, 1,536 paired decisions and every omission agree."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("folder", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
