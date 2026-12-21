"""Audit clean readouts against both parents and reconstruct intervention effects."""

import csv
import gzip
import random
import sys
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pairs
from pairs import gap, spans, require
from recount import answer


def saved():
    # Keep only the clean rows selected in the intervention. Use the original
    # table key, not the current batch index or the recorded assignment sign.
    table = {}
    for parent in (gap, spans):
        with gzip.open(parent.HERE / "data/readouts.csv.gz", "rt", newline="") as fp:
            rd = csv.reader(fp)
            require(tuple(next(rd)) == pairs.base.COLUMNS, "parent header")
            for r in rd:
                panel = pairs.select(r[1], r[2])
                if panel in pairs.PANELS:
                    k = tuple(r[:6])
                    require(k not in table, "duplicate parent row")
                    table[k] = (float(r[6]), int(r[11]))
    require(len(table) == pairs.PROMPTS, "clean rows")
    return table


def allocation(a, b):
    # Hybrid outcomes for all subsets of the positions copied from A into B.
    v = {frozenset(): b["clean"], frozenset("KGT"): a["clean"]}
    for t in "KGT":
        v[frozenset(t)] = b[t]
        v[frozenset("KGT") - {t}] = a[t]
    marg = defaultdict(list)
    for order in permutations("KGT"):
        filled = frozenset()
        for t in order:
            new = filled | {t}
            marg[t].append(v[new] - v[filled])
            filled = new
    return {t: mean(z) for t, z in marg.items()}


def totals(panel, layer, x, y, layout, rows, acc, count, primary):
    group = panel, layer
    tab = count[group]
    for start in range(0, 40, 10):
        for st in (start, start + 40):
            q = rows[st : st + 10]
            targets = [answer(layout[st + i][1]) for i in (0, 1)]
            require({x, y} == set(targets), "example targets")
            u = targets.index(x)
            v = 1 - u
            contrasts = []
            for j in range(5):
                left, right = (u, v) if not j else (1 + j + 4 * u, 1 + j + 4 * v)
                r, s = q[left], q[right]
                names = (
                    "clean",
                    "K",
                    "G",
                    "T",
                    *(pairs.PARTS if panel == "pair4" else ()),
                )
                a = {t: float(r[t + "_lo"]) for t in names}
                b = {t: float(s[t + "_lo"]) for t in names}
                c = {"J_" + t: a[t] - b[t] for t in names}
                c.update({"phi_" + t: value for t, value in allocation(a, b).items()})
                contrasts.append(c)
            for name in contrasts[0]:
                diff = (contrasts[0][name] - mean(c[name] for c in contrasts[1:])) / 2
                acc[group, name].append(diff)
            if layer == 3 and panel in ("fragment", "ascii"):
                key = layout[start][0][0]
                primary[panel, key].append(
                    (acc[group, "J_clean"][-1] - acc[group, "J_G"][-1]) / 2
                )
            for t in pairs.STATES:
                tab["hits_" + t] += sum(
                    int(r[t + "_top"]) == z for r, z in zip(q[:2], targets, strict=True)
                )
                tab["changed_" + t] += sum(
                    r[t + "_top"] != r["clean_top"] for r in q[:2]
                )
                tab["flipped_" + t] += sum(
                    float(r[t + "_lo"]) * float(r["clean_lo"]) < 0 for r in q[:2]
                )
            acc[group, "JS"].extend(float(r["G_js"]) for r in q[:2])

    for o in (0, 10):
        for t in pairs.STATES:
            checks = []
            for assignment in (o, o + 20):
                right = []
                hits = []
                for idx in (assignment, assignment + 40):
                    targets = [answer(layout[idx + i][1]) for i in (0, 1)]
                    by_target = {z: rows[idx + i] for i, z in enumerate(targets)}
                    a, b = [float(by_target[z][t + "_lo"]) for z in (x, y)]
                    checks.append(a > b)
                    right.append(a > 0 > b)
                    hits.extend(int(by_target[z][t + "_top"]) == z for z in (x, y))
                tab["four_" + t] += int(all(right))
                tab["top_" + t] += int(all(hits))
            tab["B_" + t] += int(all(checks))


def recount(data, decision):
    clean = saved()
    acc = defaultdict(list)
    count = defaultdict(Counter)
    primary = defaultdict(list)
    worst = 0
    with gzip.open(data / "readouts.csv.gz", "rt", newline="") as f:
        rd = csv.DictReader(f)
        for panel, x, y, layout in pairs.batches(gap.manifest(), spans.manifest()):
            if panel == "before":
                continue
            for layer in range(1, 6):
                rows = [next(rd) for _ in layout]
                if layer == 1:
                    for r in rows:
                        lo, top = clean.pop(tuple(r[t] for t in pairs.base.COLUMNS[:6]))
                        worst = max(worst, abs(lo - float(r["clean_lo"])))
                        require(top == int(r["clean_top"]), "baseline top")
                totals(panel, layer, x, y, layout, rows, acc, count, primary)
        require(
            next(rd, None) is None and not clean and worst <= 1e-8, "baseline coverage"
        )
    with (data / "summaries.csv").open(newline="") as fp:
        for r in csv.DictReader(fp):
            group = r["panel"], int(r["block"])
            for name, value in count.pop(group).items():
                require(int(r[name]) == value, name)
            for (g, name), values in acc.items():
                if g == group:
                    require(abs(float(r[name]) - mean(values)) < 1e-10, name)
    require(not count, "summaries")
    for panel in ("fragment", "ascii"):
        means = [mean(primary[panel, k]) for k in range(44)]
        rng = random.Random(2223)
        samples = sorted(mean(rng.choices(means, k=44)) for _ in range(20000))
        result = decision["panels"][panel]
        for field, value in (
            ("estimate", mean(means)),
            ("low", samples[499]),
            ("high", samples[19499]),
        ):
            require(abs(result[field] - value) < 1e-10, panel + " " + field)
    require(
        decision["support"] == all(r["low"] > 0 for r in decision["panels"].values()),
        "gate",
    )
    print(
        "42,240 baselines, original max error",
        worst,
        "all allocation orders, example-derived signs and middle-block intervals passed",
    )
