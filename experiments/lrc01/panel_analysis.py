"""Score only saved outputs. No torch/model access."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import sys
from itertools import product
from pathlib import Path
from statistics import mean
from statistics import median as med

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archive import write
from design import HERE, KINDS, N, panels

CELLS = tuple(product([1, -1], repeat=2))
D = [f"d{i}" for i in range(8)]


def require(test, msg):
    if not test:
        raise ValueError(msg)


def cell(a, b, ds, m, o):
    """X minus Y throughout; orient only the correctness and binding contrasts."""
    require((m, o) in CELLS and len(ds) == 8, "cell design")
    c = med(ds)
    x, y = m * a, -m * b
    u, v = m * (a - c), -m * (b - c)
    sham = m * (mean(ds[:4]) - mean(ds[4:])) / 2
    return dict(
        m=m,
        o=o,
        c=c,
        d_range=max(ds) - min(ds),
        split_gap=abs(med(ds[:4]) - med(ds[4:])),
        L_a=a,
        L_b=b,
        mid=(a + b) / 2,
        mid_D=(a + b) / 2 - c,
        aligned=m * (a - b) / 2,
        sham=sham,
        raw=int(min(x, y) > 0),
        relative=int(min(u, v) > 0),
        strong=int(min(x, y) >= 1),
        relative_strong=int(min(u, v) >= 1),
    )


def factorial(cells, neutral, neutral_key):
    require(
        len(cells) == 4 and {(r["m"], r["o"]) for r in cells} == set(CELLS),
        "incomplete block",
    )
    t = mean(r["aligned"] for r in cells)
    sham = mean(r["sham"] for r in cells)
    c = mean(r["c"] for r in cells)
    return dict(
        T=t,
        T0=sham,
        adjusted=t - sham,
        T_a_first=mean(r["aligned"] for r in cells if r["o"] == 1),
        T_b_first=mean(r["aligned"] for r in cells if r["o"] == -1),
        key=mean((r["L_a"] - r["L_b"]) / 2 for r in cells),
        neutral_key=neutral_key,
        c=c,
        neutral=neutral,
        exposure=c - neutral,
        mapping=mean(r["c"] * r["m"] for r in cells),
        order=mean(r["c"] * r["o"] for r in cells),
        x_first=mean(r["c"] * r["m"] * r["o"] for r in cells),
    )


def bootstrap(values):
    gen = random.Random(2101)
    draws = sorted(med(gen.choices(values, k=len(values))) for _ in range(10000))
    return [draws[249], draws[9749]]


def load(folder):
    meta = json.loads((folder / "run.json").read_text())
    require(meta["max_check"] <= 1e-9 and meta["rows"] == 208 * 58, "failed checks")
    require(
        meta["model_sha256"]
        == dict(
            line.split()
            for line in (HERE.parent / "lrc00" / "hashes.txt").read_text().splitlines()
        )["step143000"],
        "weights",
    )
    plan = (HERE / "panel.json").read_bytes()
    require(hashlib.sha256(plan).hexdigest() == meta["panel_sha256"], "manifest digest")
    raw = folder / "readouts.csv"
    content = (
        raw.read_bytes()
        if raw.is_file()
        else gzip.decompress(raw.with_suffix(".csv.gz").read_bytes())
    )
    require(
        hashlib.sha256(content).hexdigest() == meta["readouts_sha256"],
        "readouts digest",
    )
    data = {}
    for row in csv.DictReader(content.decode().splitlines()):
        key = (
            row["panel"],
            int(row["block"]),
            int(row["m"]),
            int(row["o"]),
            row["query"],
        )
        require(key not in data, "duplicate row")
        for k in ("lo", "logpx", "logpy", "pc_share"):
            if row[k] != "":
                row[k] = float(row[k])
                require(math.isfinite(row[k]), "nonfinite")
        require(abs(row["logpx"] - row["logpy"] - row["lo"]) < 1e-9, "margin identity")
        for k in ("top", "rankx", "ranky"):
            row[k] = int(row[k])
        data[key] = row
    require(len(data) == meta["rows"], "row count")
    return list(panels(json.loads(plan))), data


def read_block(tag, i, info, data):
    def take(m, o, labels):
        return {q: data.pop((tag, i, m, o, q)) for q in labels}

    neutral = take(0, 0, ["a", "b", *D])
    base = med(neutral[d]["lo"] for d in D)
    cells = []
    for m, o in CELLS:
        r = take(m, o, ["a", "b", *D, "pc1", "rest"])
        a, b = r["a"]["lo"], r["b"]["lo"]
        item = cell(a, b, [r[d]["lo"] for d in D], m, o)
        x, y = (info["x"], info["y"]) if m == 1 else (info["y"], info["x"])
        item.update(
            top_both=int(r["a"]["top"] == x and r["b"]["top"] == y),
            pc_share=r["a"]["pc_share"],
        )
        for k in ("logpx", "logpy", "rankx", "ranky"):
            item[k] = med(r[d][k] for d in D)
        for name in ("pc1", "rest"):
            delta = m * (a - r[name]["lo"])
            sep = m * (a - b)
            item[name + "_delta"] = delta
            item[name + "_e"] = delta / sep if sep >= 2 else None
            item[name + "_switch"] = int(m * a > 0 and m * r[name]["lo"] < 0)
        cells.append(dict(panel=tag, block=i, **item))
    block = factorial(cells, base, (neutral["a"]["lo"] - neutral["b"]["lo"]) / 2)
    for k in ("logpx", "logpy", "rankx", "ranky"):
        block[k] = med(r[k] for r in cells)
        block["neutral_" + k] = med(neutral[d][k] for d in D)
    for k in ("raw", "relative", "strong", "relative_strong", "top_both"):
        block[k] = sum(r[k] for r in cells)
    return dict(panel=tag, block=i, **block), cells


def score(folder, out):
    plan, data = load(folder)
    blocks, rows = [], []
    for tag, i, r in plan:
        block, cells = read_block(tag, i, r, data)
        blocks.append(block)
        rows.extend(cells)
    require(not data, "unexpected records")
    write(out / "blocks.csv", blocks)
    write(out / "cells.csv", rows)
    groups = {k: [r for r in blocks if r["panel"] == k] for k in ["primary", *KINDS]}
    summary = {}
    for tag, g in groups.items():
        panel = [r for r in rows if r["panel"] == tag]
        metrics = (
            "T",
            "T0",
            "adjusted",
            "key",
            "neutral_key",
            "T_a_first",
            "T_b_first",
            "c",
            "neutral",
            "exposure",
            "mapping",
            "order",
            "x_first",
            "logpx",
            "logpy",
            "rankx",
            "ranky",
            "neutral_logpx",
            "neutral_logpy",
            "neutral_rankx",
            "neutral_ranky",
        )
        rec = {
            "blocks": len(g),
            "cells": len(panel),
            "median": {k: med(b[k] for b in g) for k in metrics},
        }
        for k in ("raw", "relative", "strong", "relative_strong", "top_both"):
            rec[k] = sum(b[k] for b in g)
            rec[k + "_all4"] = sum(b[k] == 4 for b in g)
        for a, b in product([0, 1], repeat=2):
            rec[f"raw{a}_relative{b}"] = sum(
                (r["raw"], r["relative"]) == (a, b) for r in panel
            )
        for k in ("d_range", "split_gap", "pc_share", "pc1_delta", "rest_delta"):
            rec["median"][k] = med(r[k] for r in panel)
        rec["positive_T"] = sum(r["T"] > 0 for r in g)
        rec["a_correct"] = sum(r["m"] * r["L_a"] > 0 for r in panel)
        for k in ("pc1", "rest"):
            effect = [r[k + "_e"] for r in panel if r[k + "_e"] is not None]
            rec[k + "_n"] = len(effect)
            rec["median"][k + "_e"] = med(effect) if effect else None
            rec[k + "_switch"] = sum(r[k + "_switch"] for r in panel)
        if tag == "primary":
            require(len(g) == N, "primary size")
            rec["ci95_adjusted"] = bootstrap([r["adjusted"] for r in g])
            rec["support"] = rec["ci95_adjusted"][0] > 0
        elif tag != "reference":
            ref = {r["block"]: r for r in groups["reference"]}
            rec["median_delta_to_reference"] = {
                k: med(b[k] - ref[b["block"]][k] for b in g) for k in metrics
            }
        summary[tag] = rec
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    print(score(args.input, args.out)["primary"])
