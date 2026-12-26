"""Independent calculation from demonstration IDs, log probabilities and winner IDs."""

import csv
import gzip
import math
import sys
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gap import require


def mass(r):
    a, b = math.exp(float(r["logpx"])), math.exp(float(r["logpy"]))
    require(a + b <= 1 + 1e-12, "probability mass")
    return a, b, max(0, 1 - a - b)


def check_js(p, q):
    # Pool outputs other than X and Y. This gives a lower bound, not exact JS.
    lower = 0
    for a, b in zip(mass(p), mass(q), strict=True):
        if a:
            lower += 0.5 * a * math.log(2 * a / (a + b))
        if b:
            lower += 0.5 * b * math.log(2 * b / (a + b))
    require(lower <= float(q["js"]) + 1e-10, "JS lower bound")


def answer(seq):
    # The key occurs in four examples. Under 'same' an inserted word
    # occurs in all eight. Other query spacers are absent from examples.
    require(len(seq) in (59, 86), "input length")
    width = 2 if len(seq) == 59 else 5
    stride = width + 5
    possible = [w for w in seq[-width - 1 : -1] if seq[: 8 * stride].count(w) == 4]
    require(len(possible) == 1, "one demonstrated key")
    values = [
        seq[j + width + 1]
        for j in range(0, 8 * stride, stride)
        if possible[0] in seq[j : j + width] and seq[j + width] == seq[-1]
    ]
    require(len(values) == 2 and len(set(values)) == 1, "one answer shown twice")
    return values[0]


def recount(report, data_dir, layout, *, crossed=False):
    """Use actual example tokens and saved log p, independently of label formulas."""
    totals = defaultdict(Counter)
    pairs = defaultdict(list)
    margins = defaultdict(list)
    individual = defaultdict(list)
    with gzip.open(data_dir / "readouts.csv.gz", "rt", newline="") as fp:
        reader = csv.DictReader(fp)
        for x, y, batch in layout.batches(layout.manifest()):
            data = [next(reader) for _ in batch]
            for a, b in zip(data[:40], data[40:], strict=True):
                check_js(a, b)
            for start in range(0, 40, 10):
                frame, name, tag, m, o, _ = batch[start][0]
                task, mode, probe, first, _ = tag.split("_")
                key = (name, probe, mode) if crossed else (name, task, mode)
                tab = totals[key]
                success = []
                wins = []
                diffs = []
                for idx in (start, start + 40):
                    targets = [answer(batch[idx + i][1]) for i in (0, 1)]
                    require(set(targets) == {x, y}, "distinct answers")
                    z = data[idx : idx + 10]
                    # Sort by the answer found in the prompt rather than by m.
                    u = targets.index(x)
                    v = 1 - u
                    logs = [float(r["logpx"]) - float(r["logpy"]) for r in z]
                    success.append(logs[u] > 0 > logs[v])
                    for j, i in enumerate((u, v)):
                        win = int(z[i]["top"]) == targets[i]
                        wins.append(win)
                        suffix = "xy"[j]
                        individual[key].append(
                            (float(z[i]["logp" + suffix]), int(z[i]["rank" + suffix]))
                        )
                    q = [logs[u] - logs[v]]
                    q.extend(
                        logs[2 + 4 * u + j] - logs[2 + 4 * v + j] for j in range(4)
                    )
                    diffs.append(q)
                    margins[key].append((q[0] - math.fsum(q[1:]) / 4) / 2)
                aligned = [min(p, q) > 0 for p, q in zip(*diffs, strict=True)]
                anti = max(diffs[0][0], diffs[1][0]) < 0
                tab.update(
                    dict(
                        cells=1,
                        ordered=int(aligned[0]),
                        reverse=int(anti),
                        four=int(all(success)),
                        top=int(all(wins)),
                        hits=sum(wins),
                        D_ordered=sum(aligned[1:]),
                    )
                )
                pairs[key, frame, first, probe, o].append(
                    (m, aligned, anti, all(success), all(wins))
                )
        require(next(reader, None) is None, "trailing input")
    for (key, *_), entries in pairs.items():
        a, b = entries
        require(a[0] == -b[0], "assignment swap")
        flags = [int(a_hit and b_hit) for a_hit, b_hit in zip(a[1], b[1], strict=True)]
        totals[key].update(
            dict(
                pairs=1,
                joint=flags[0],
                joint_D=sum(flags[1:]),
                joint_reverse=int(a[2] and b[2]),
                joint_four=int(a[3] and b[3]),
                joint_top=int(a[4] and b[4]),
            )
        )
    require(
        (len(totals), len(pairs)) == ((96, 16896) if crossed else (24, 8448)),
        "panel size",
    )
    with (data_dir / "arms.csv").open(newline="") as fp:
        for r in csv.DictReader(fp):
            key = (
                (r["family"], r["order"], r["d"] + "x" + r["q"])
                if crossed
                else (r["family"], r["task"], r["mode"])
            )
            tab = totals.pop(key)
            for k, v in tab.items():
                require(int(r[k]) == v, f"{key} {k}")
            for idx, field in enumerate(("median_lp", "median_rank")):
                require(
                    float(r[field]) == median(v[idx] for v in individual[key]), field
                )
            estimates = dict(
                J=math.fsum(margins[key]) / len(margins[key]),
                joint_minus_D=(4 * tab["joint"] - tab["joint_D"]) / (4 * tab["pairs"]),
                joint_minus_reverse=(tab["joint"] - tab["joint_reverse"])
                / tab["pairs"],
            )
            for label, v in estimates.items():
                require(abs(float(r[label]) - v) < 1e-10, label)
                if key == ("pair_fragment", "mixed", "4x4"):
                    require(
                        abs(v - report["estimates"][label]["estimate"]) < 1e-10,
                        "distance " + label,
                    )
                if key[1:] == ("opposed", "fresh"):
                    target = report["estimates"][key[0]][label]["estimate"]
                    require(abs(target - v) < 1e-10, "decision " + label)
    require(not totals, "missing arm")
    if crossed:
        failures = [
            m
            for m in ("J", "joint_minus_D", "joint_minus_reverse")
            if report["estimates"][m]["low"] <= 0
        ]
        require(
            failures == report["failed"] and report["support"] == bool(not failures),
            "4x4 decision",
        )
        print(
            "Recount from example IDs and log p passed for 96 arms and 16,896 assignment pairs"
        )
        return
    failed = [
        [kind, key]
        for kind, key in product(
            ("tail_fragment", "tail_ascii"),
            ("J", "joint_minus_D", "joint_minus_reverse"),
        )
        if report["estimates"][kind][key]["low"] <= 0
    ]
    require(
        failed == report["failed"] and report["support"] == bool(not failed), "decision"
    )
    print(
        "Recount from example IDs and log p passed for 24 arms and 8,448 assignment pairs"
    )
