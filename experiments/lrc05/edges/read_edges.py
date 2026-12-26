"""Post hoc. Which of two lists changes answers along the given edge? No new inference."""

import argparse
import csv
import gzip
import itertools
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze05
from plan05 import ARMS, BANKS, GAPS, MODES, N, SIGNS, frame, manifest, require

HERE = Path(__file__).resolve().parent

# Positive then negative endpoint along the coordinate that changes.
EDGES = (("u", 0, 1), ("u", 3, 2), ("w", 0, 3), ("w", 1, 2))
CONDITIONS = ("clean", *MODES)
LEVELS = ("single", "unsigned", "signed")


def folders(src):
    for bank in BANKS:
        with gzip.open(
            src / ("panel_" + bank + ".csv.gz"), "rt", encoding="ascii", newline=""
        ) as fp:
            for i, block in itertools.groupby(
                csv.DictReader(fp), key=lambda r: int(r["plane"])
            ):
                samples = {}
                for row in block:
                    v = int(row["point"])
                    if v >= 4:
                        continue
                    key = (
                        int(row["frame"]),
                        row["axis"],
                        row["arm"],
                        int(row["m"]),
                        int(row["o"]),
                        int(row["gap"]),
                        v,
                    )
                    require(key not in samples, "repeated measurement")
                    samples[key] = row
                require(len(samples) == 4 * 20 * 2 * 4, "lists")
                yield i, bank, samples


def read(samples, f, a, arm, m, o, q, v):
    if arm == "flat" and a == "w":
        a, m = "u", -m
    return samples[f, a, arm, m, o, q, v]


def score(first, second, polarities):
    # Both vectors are in the same list order. Apart from scoring, swapping the
    # list sets just exchanges the columns. No vertex sign enters the decision.
    require(len(first) == len(second) == len(polarities) == 16, "4 frames x 4 lists")
    singles = [abs(x) - abs(y) for x, y in zip(first, second, strict=True)]
    return dict(
        single=sum(z > 0 for z in singles),
        tied=sum(z == 0 for z in singles),
        unsigned1=fmean(map(abs, first)),
        unsigned2=fmean(map(abs, second)),
        G1=fmean(x * t for x, t in zip(first, polarities, strict=True)),
        G2=fmean(x * t for x, t in zip(second, polarities, strict=True)),
    )


def measure(plan, i, bank, samples, q, arm, edge, pos, neg):
    keys = ("lo", *(edge + "_" + m + "_lo" for m in MODES))
    start = 4 * BANKS.index(bank)
    other = "w" if edge == "u" else "u"
    contrasts = defaultdict(list)
    polarities = []
    for f, m, o in itertools.product(range(start, start + 4), SIGNS, SIGNS):
        polarities.append(
            m * o * (frame(plan, i, f)["split_sign"] if arm == "split" else 1)
        )
        for a in (edge, other):
            x = read(samples, f, a, arm, m, o, q, pos)
            y = read(samples, f, a, arm, m, o, q, neg)
            for k in keys:
                contrasts[a, k].append((float(x[k]) - float(y[k])) / 2)
    for k, mode in zip(keys, CONDITIONS, strict=True):
        values = score(contrasts[edge, k], contrasts[other, k], polarities)
        if arm == "flat":
            require(
                values["unsigned1"] == values["unsigned2"]
                and values["G1"] == -values["G2"],
                "flat identity",
            )
        yield dict(
            plane=i,
            bank=bank,
            q=q,
            arm=arm,
            mode=mode,
            edge=edge,
            positive=pos,
            negative=neg,
            **values,
        )


def closer(x, y):
    require(math.isclose(x, y, abs_tol=1e-11, rel_tol=1e-11), "J identity")


def check(src, rows):
    # Reuse only reported values in these checks, not for the observer.
    by_bank = defaultdict(list)
    by_swap = defaultdict(list)
    for r in rows:
        k = r["plane"], r["q"], r["arm"]
        if r["mode"] == "clean":
            by_bank[*k, r["bank"], r["edge"]].append(r["G1"])
        k = k + (r["mode"],)
        by_swap[k].append(r["G1"])
    with (src / "assignment.csv").open(newline="") as fp:
        for r in csv.DictReader(fp):
            for a in ARMS:
                pair = by_bank.pop(
                    (int(r["plane"]), int(r["q"]), a, r["bank"], r["axis"])
                )
                require(len(pair) == 2, "two parallel edges")
                closer(fmean(pair), float(r[a]))
    with (src / "units.csv").open(newline="") as fp:
        for r in csv.DictReader(fp):
            if r["relation"] != "cross":
                continue
            k = int(r["plane"]), int(r["q"]), r["arm"]
            group = by_swap.pop(k + (r["mode"],))
            require(len(group) == 8, "two banks x four edges")
            closer(fmean(group), float(r["after"]))
            if r["mode"] == MODES[0]:
                closer(fmean(by_swap.pop(k + ("clean",))), float(r["J"]))
    require(not by_bank and not by_swap, "leftover groups")


def vote(row, level):
    if level == "single":
        return row["single"], row["tied"]
    if level == "signed":
        x, y = abs(row["G1"]), abs(row["G2"])
    else:
        require(level == "unsigned", "summary")
        x, y = row["unsigned1"], row["unsigned2"]
    return int(x > y), int(x == y)


def summarize(rows):
    groups = defaultdict(dict)
    for row in rows:
        g = row["q"], row["arm"], row["mode"]
        k = row["plane"], row["edge"], row["positive"], row["bank"]
        require(k not in groups[g], "edge key")
        groups[g][k] = row
    for q, arm, mode in itertools.product(GAPS, ARMS, CONDITIONS):
        data = groups.pop((q, arm, mode))
        require(len(data) == N * 8, "bank count")
        pairs = [
            [data[i, e, pos, b] for b in BANKS]
            for i, (e, pos, _) in itertools.product(range(N), EDGES)
        ]
        for level in LEVELS:
            result = dict(
                q=q,
                arm=arm,
                mode=mode,
                observer=level,
                inputs=4 if level == "single" else 64,
                n_bank=N * 4 * (16 if level == "single" else 1),
            )
            for j, b in enumerate(BANKS):
                votes = [vote(pair[j], level) for pair in pairs]
                result[b] = sum(x for x, _ in votes)
                result[b + "_ties"] = sum(y for _, y in votes)
            pooled = level != "single"
            signed = level == "signed"
            result["both"] = (
                sum(all(vote(r, level)[0] for r in pair) for pair in pairs)
                if pooled
                else None
            )
            result["positive_both"] = (
                sum(all(r["G1"] > 0 for r in pair) for pair in pairs)
                if signed
                else None
            )
            result["negative_both"] = (
                sum(all(r["G1"] < 0 for r in pair) for pair in pairs)
                if signed
                else None
            )
            result["both_and_positive"] = (
                sum(
                    all(vote(r, level)[0] and r["G1"] > 0 for r in pair)
                    for pair in pairs
                )
                if signed
                else None
            )
            result["both_and_negative"] = (
                sum(
                    all(vote(r, level)[0] and r["G1"] < 0 for r in pair)
                    for pair in pairs
                )
                if signed
                else None
            )
            yield result
    require(not groups, "extra modes")


def run(src, out):
    plan = manifest()
    rows = []
    for i, b, samples in folders(src):
        for q, a, e in itertools.product(GAPS, ARMS, EDGES):
            rows.extend(measure(plan, i, b, samples, q, a, *e))
    require(len(rows) == 36864, "edge coverage")
    check(src, rows)
    summary = list(summarize(rows))
    out.mkdir(parents=True, exist_ok=False)
    analyze05.table(out / "contrasts.csv", rows)
    analyze05.table(out / "summary.csv", summary)
    print("All 36,864 bank and edge records reconstruct the reported J values.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(HERE.parent / "data", args.out)
