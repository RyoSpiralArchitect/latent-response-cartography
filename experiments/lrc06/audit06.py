"""Second reading from the raw rows and the actual answers following each key.

No task parser, observer, resampling routine, orientation field, or point map
from the scoring path. The tokenizer-free demonstration builder is shared.
"""

import csv
import gzip
import json
import math
import random
import sys
from collections import defaultdict
from itertools import groupby
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lrc05"))
import plan05 as plan
from plan05 import require


PAIRS = ((0, 1, "u"), (3, 2, "u"), (0, 3, "w"), (1, 2, "w"))
ANCHOR = {"u": (-5, -7), "w": (-6, -8)}
CUTOFF = 0.0000001


def recover(frame, stem, axis, arm):
    x, y, _ = frame["names"]

    def answers(ident):
        ids = [stem[j + 3] for j in range(2, 96, 8) if stem[j] == ident]
        require(len(ids) == 2 and set(ids) <= {x, y}, "key usage")
        return [1 if z == x else -1 for z in ids]

    pos, neg = map(answers, ANCHOR[axis])
    if arm == "map":
        require(pos[0] == pos[1] == -neg[0] == -neg[1], "inconsistent assignment")
        return pos[0]
    if arm == "split":
        require(pos[0] == -pos[1] == -neg[0] == neg[1], "no split")
        return pos[0] * frame["split_sign"]
    require(arm == "flat" and len(set(pos + neg)) == 1, "flat answer")
    # Sign of the first real key compared with the unreversed slot.
    order = 1 if stem[10] == -(5 + frame["order"][0]) else -1
    return pos[0] * order


def read_plane(rows, frames):
    # Convert every list to two arrays of four values, one per vertex.
    signs = {}
    contrasts = defaultdict(list)
    values = defaultdict(list)
    reading = {}
    total = 0
    for row in rows:
        i, f, k, q, j = (int(row[key]) for key in ("plane", "frame", "k", "q", "point"))
        cell = (int(row["m"]), int(row["o"]))
        axis, arm = row["axis"], row["arm"]
        idx = (f, axis, arm, cell)
        if idx not in signs:
            frame = frames[8 * i + f]
            stem = plan.templates(frame, axis, arm, *cell)
            signs[idx] = recover(frame, stem, axis, arm)
        label = signs[idx]
        odds = float(row["lo"])
        z = (q, k, f // 4, arm, axis, j)
        contrasts[z].append(odds * label)
        values[z].append(odds)
        if arm == "map":
            reading[f, axis, cell, q, k, j] = (
                odds,
                int(row["top"]),
                float(row["margin"]),
                float(row["js_u"]),
                float(row["js_w"]),
            )
        total += 1
    require(
        total == 3840 and len(signs) == 160 and len(reading) == 1536,
        "independent plane counts",
    )
    require(all(len(r) == 16 for r in contrasts.values()), "list count")
    return contrasts, values, reading


def alt_stats(based, arm, axis, x, y, tables, omit=None):
    signed, raw, _ = tables
    source = "u" if arm == "flat" else axis
    sign = -1 if arm == "flat" and axis == "w" else 1
    a = (*based, arm, source, x)
    b = (*based, arm, source, y)
    keep = [j for j in range(16) if j // 4 != omit]

    # Contrast at each point first. Then subtract the two values.
    def point(z):
        return math.fsum(signed[z][j] for j in keep) / len(keep)

    unsigned = math.fsum(abs(raw[a][j] - raw[b][j]) for j in keep) / (2 * len(keep))
    return sign * (point(a) - point(b)) / 2, unsigned


def audit_edge(row, tables):
    q, k, e = (int(row[key]) for key in ("q", "k", "edge"))
    x, y, c = PAIRS[e]
    r = "u" if c == "w" else "w"
    require(
        (int(row["P"]), int(row["N"]), row["axis_name"]) == (x, y, c),
        "edge orientation",
    )
    joint = [True] * 7
    for bank, label in enumerate(("A", "B")):
        wins = {}
        for arm in ("map", "split", "flat"):
            u, v = alt_stats((q, k, bank), arm, c, x, y, tables)
            a, b = alt_stats((q, k, bank), arm, r, x, y, tables)
            for name, val in zip(("Gc", "Uc", "Gr", "Ur"), (u, v, a, b), strict=True):
                recorded = float(row[f"{label}_{arm}_{name}"])
                require(abs(recorded - val) < 1e-11, "slot vs column contrast")
            wins[arm] = (
                abs(u) > abs(a) + CUTOFF,
                u > abs(a) + CUTOFF,
                v > b + CUTOFF,
                u > CUTOFF,
            )
            if arm == "flat":
                require(
                    abs(abs(u) - abs(a)) <= CUTOFF and abs(v - b) <= CUTOFF,
                    "flat parity",
                )
        stable = wins["map"][1]
        for j in range(4):
            g = alt_stats((q, k, bank), "map", c, x, y, tables, j)[0]
            other = alt_stats((q, k, bank), "map", r, x, y, tables, j)[0]
            stable = stable and g > abs(other) + CUTOFF
        current = (*wins["map"], *wins["split"][:2], stable)
        joint = [s and z for s, z in zip(current, joint, strict=True)]
    names = (
        "axis",
        "success",
        "unsigned",
        "positive",
        "split",
        "split_positive",
        "stable",
    )
    require(
        tuple(map(int, joint)) == tuple(int(row[name]) for name in names),
        "independent prediction",
    )
    # Check that every single map list contributed to the no-change screen.
    entries = tables[-1]
    count = 0
    raw = [0] * 4
    for f in range(8):
        for axis in ("u", "w"):
            for cell in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                one = entries[f, axis, cell, q, k, x]
                two = entries[f, axis, cell, q, k, y]
                count += 1
                same = one[1] == two[1]
                close = one[3 if c == "u" else 4] <= 0.05
                ok = (
                    close
                    and same
                    and 2 <= one[1] <= 50276
                    and one[2] >= 0.1
                    and two[2] >= 0.1
                )
                raw[0] += int(min(one[0], two[0]) > 0 or max(one[0], two[0]) < 0)
                raw[1] += int(same)
                raw[2] += int(close)
                raw[3] += int(ok)
    require(
        count == 64
        and raw
        == [int(row[k]) for k in ("same_binary", "same_top", "close", "robust")],
        "paired behavior",
    )
    require(
        (int(row["unchanged"]), int(row["strict"]))
        == (int(min(raw[:3]) == 64), int(raw[0] == raw[3] == 64)),
        "unchanged screen",
    )
    return [int(joint[j]) for j in (1, 2, 4)]


def resample(totals, decision):
    rng = random.Random(206061800)
    data = [[], [], []]
    empty = 0
    for _ in range(20000):
        n = s = u = t = 0
        for _ in range(128):
            a, b, c, d = totals[int(128 * rng.random())]
            n += a
            s += b
            u += c
            t += d
        if n == 0:
            empty += 1
            continue
        data[0].append(s / n)
        data[1].append((s - u) / n)
        data[2].append((s - t) / n)
    require(empty == decision["empty"], "bootstrap zeros")
    denom = sum(row[0] for row in totals)
    enough = sum(row[0] > 0 for row in totals)
    require(denom == decision["n"] and enough == decision["represented"], "coverage")
    ok = denom >= 192 and enough >= 80 and not empty
    for col, name, target in zip(
        data, ("success", "minus_unsigned", "minus_split"), (0.5, 0, 0), strict=True
    ):
        col.sort()
        ci = None if empty else [col[500], col[19499]]
        require(ci == decision["estimates"][name]["ci95"], "independent bootstrap")
        ok = ok and ci[0] > target
    require(ok == decision["supported"], "audit result")


def audit(raw, out):
    frames = json.loads((HERE / "frames.json").read_bytes())["frames"]
    with (raw / "solo.csv").open() as fp:
        solo = {
            (int(z["plane"]), int(z["k"]), int(z["edge"])): z
            for z in csv.DictReader(fp)
        }
    require(len(solo) == 1536, "solo count")
    totals = []
    compressed = raw / "context.csv.gz"
    file = (
        gzip.open(compressed, "rt", encoding="ascii")
        if compressed.exists()
        else (raw / "context.csv").open()
    )
    with file as fp, (out / "edges.csv").open() as ef:
        stream = csv.DictReader(ef)
        for i, (ident, rows) in enumerate(
            groupby(csv.DictReader(fp), key=lambda r: int(r["plane"]))
        ):
            require(i == ident, "independent ordering")
            tables = read_plane(rows, frames)
            hits = []
            for _ in range(24):
                row = next(stream)
                require(int(row["plane"]) == i, "edge plane order")
                q, k, e = (int(row[key]) for key in ("q", "k", "edge"))
                z = solo[i, k, e]
                gate = (
                    int(z["top_p"]) == int(z["top_n"])
                    and int(z["top_p"]) in range(2, 50277)
                    and float(z["gap_p"]) >= 0.1
                    and float(z["gap_n"]) >= 0.1
                    and float(z["js"]) <= 0.05
                )
                require(int(row["eligible"]) == gate, "independent eligibility")
                score = audit_edge(row, tables)
                if gate and q == 1 and k == 2:
                    hits.append(score)
            totals.append([len(hits), *(sum(row[o] for row in hits) for o in range(3))])
        require(next(stream, None) is None and len(totals) == 128, "audit coverage")
    resample(totals, json.loads((out / "decision.json").read_bytes()))
    return [sum(col) for col in zip(*totals, strict=True)]
