"""Read the preserved LRC-03B outputs. No model or tokenizer required."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spans
from spans import DIST, base, require
import evaluate
import score

GAPS = list(product(DIST, repeat=2))
CELLS = (
    "ordered",
    "reverse",
    "order_1nat",
    "four",
    "strong",
    "top",
    "hits",
    "D_ordered",
    "D_four",
    "changed",
    "tie",
)
JOINT = ("joint", "joint_reverse", "joint_D", "joint_four", "joint_top")
AVERAGED = ("s", "control", "J", "js", "joint_minus_D", "joint_minus_reverse")


def source(folder):
    meta = json.loads((folder / "run.json").read_bytes())
    for key, v in dict(
        panel_sha256=spans.PLAN,
        inputs_sha256=spans.INPUTS,
        step=143000,
        rows=spans.ROWS,
        experiment="LRC-03B",
        weights_sha256=base.MODEL,
        tokenizer_sha256=base.TOKENIZER,
        lock_sha256=base.LOCK,
        device="cpu",
        threads=8,
        dtype="float64",
        max_allowed_logit_error=1e-8,
    ).items():
        require(meta[key] == v, "metadata " + key)
    checks = meta["direct_checks"]
    expected = {
        (k, kind, f"opposed_{d}x{q}_{order}_p_p")
        for k, kind, order, d, q in product(
            (0, 43), spans.KINDS, spans.ORDERS, (0, 4), (0, 4)
        )
    }
    require(
        len(checks) == 48
        and {(r["frame"], r["kind"], r["tag"]) for r in checks} == expected
        and all(0 <= r["max_abs_logit_error"] <= 1e-8 for r in checks),
        "cache validation",
    )
    raw = folder / "readouts.csv"
    zipped = folder / "readouts.csv.gz"
    require(raw.is_file() != zipped.is_file(), "one raw table")
    h = hashlib.sha256()
    opener = raw.open("rb") if raw.is_file() else gzip.open(zipped, "rb")
    with opener as fp:
        for line in fp:
            h.update(line)
            yield line.decode("ascii")
    require(h.hexdigest() == meta["readouts_sha256"], "readouts digest")


def read(folder):
    records = csv.reader(source(folder), strict=True)
    require(tuple(next(records)) == base.COLUMNS, "header")
    output = []
    for x, y, batch in spans.batches(spans.manifest()):
        rows = [
            score.read_one(next(records, []), key, x, y, i >= 40)
            for i, (key, _) in enumerate(batch)
        ]
        for idx in range(0, 40, 10):
            r = evaluate.cell(
                batch[idx][0], rows[idx : idx + 10], rows[40 + idx : 50 + idx], x, y
            )
            d, q = map(int, r.pop("mode").split("x"))
            r.update(order=r.pop("probe"), d=d, q=q)
            output.append(r)
    require(next(records, None) is None and len(output) * 20 == spans.ROWS, "coverage")
    return output


def frame(rows):
    require(len(rows) == 8, "frame size")
    idx = {(r["first"], r["o"], r["m"]): r for r in rows}
    pairs = [(idx[t, o, 1], idx[t, o, -1]) for t, o in product("pq", (1, -1))]
    result = {name: rows[0][name] for name in ("family", "order", "d", "q", "k")}
    for name in CELLS:
        result[name] = sum(r[name] for r in rows)
    for name, src in (
        ("joint", "ordered"),
        ("joint_reverse", "reverse"),
        ("joint_four", "four"),
        ("joint_top", "top"),
    ):
        result[name] = sum(a[src] * b[src] for a, b in pairs)
    result["joint_D"] = sum((a["D_mask"] & b["D_mask"]).bit_count() for a, b in pairs)
    result["joint_minus_D"] = result["joint"] / 4 - result["joint_D"] / 16
    result["joint_minus_reverse"] = (result["joint"] - result["joint_reverse"]) / 4
    for name in ("s", "control", "J", "js"):
        result[name] = mean(r[name] for r in rows)
    return result


def arm(rows, frames):
    require(len(rows) == 352 and len(frames) == 44, "arm size")
    r = {name: rows[0][name] for name in ("family", "order", "d", "q")}
    r.update(cells=352, pairs=176)
    for name in CELLS + JOINT:
        r[name] = sum(f[name] for f in frames)
    for name in AVERAGED:
        r[name] = mean(f[name] for f in frames)
    for name in ("lp", "rank"):
        r["median_" + name] = median(
            row[j + "_" + name] for row in rows for j in ("pa", "pb", "qa", "qb")
        )
    r["frames_joint"] = sum(t["joint"] > 0 for t in frames)
    r["frames_four"] = sum(t["four"] > 0 for t in frames)
    return r


def contrast(f):
    inner = (1, 2, 4)
    return dict(
        demo=f[1, 0] - f[0, 0],
        query=f[0, 1] - f[0, 0],
        both=f[1, 1] - f[0, 0],
        demo_minus_query=f[1, 0] - f[0, 1],
        interaction=f[1, 1] - f[1, 0] - f[0, 1] + f[0, 0],
        matched=mean(f[j, j] for j in inner)
        - mean(f[a, b] for a, b in product(inner, repeat=2) if a != b),
        far_minus_near=f[4, 4] - f[1, 1],
    )


def interval(values, draws):
    require(len(values) == 44, "44 frames")
    v = [(a + b) / 2 for a, b in zip(values[::2], values[1::2], strict=True)]
    bs = sorted(math.fsum(v[j] for j in draw) / 22 for draw in draws)
    loo = [mean(v[:i] + v[i + 1 :]) for i in range(22)]
    return dict(
        estimate=mean(v),
        low=bs[499],
        high=bs[19499],
        positive=sum(t > 0 for t in v),
        loo_min=min(loo),
        loo_max=max(loo),
    )


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["family"], r["order"], r["d"], r["q"], r["k"]].append(r)
    rng = random.Random(2213)
    draws = [rng.choices(range(22), k=22) for _ in range(20000)]
    arms, individual, comparisons = [], [], []
    estimates = {}
    for kind, order in product(spans.KINDS, spans.ORDERS):
        tab = {}
        for d, q in GAPS:
            grouped = [groups.pop((kind, order, d, q, k)) for k in range(44)]
            ff = [frame(g) for g in grouped]
            tab[d, q] = ff
            individual.extend(ff)
            arms.append(arm([r for g in grouped for r in g], ff))
        if (kind, order) == ("pair_fragment", "mixed"):
            estimates = {
                key: interval([f[key] for f in tab[4, 4]], draws)
                for key in evaluate.PRIMARY
            }
        for key, denom in (("J", 1), ("joint", 4), ("four", 8), ("top", 8)):
            contrasts = [
                contrast({g: tab[g][k][key] / denom for g in GAPS}) for k in range(44)
            ]
            for name in contrasts[0]:
                stats = interval([r[name] for r in contrasts], draws)
                comparisons.append(
                    dict(family=kind, order=order, metric=key, contrast=name, **stats)
                )
    require(not groups and len(estimates) == 3, "full coverage")
    failed = [key for key, v in estimates.items() if v["low"] <= 0]
    decision = dict(
        family="pair_fragment",
        order="mixed",
        d=4,
        q=4,
        clusters=22,
        support=not failed,
        failed=failed,
        estimates=estimates,
    )
    return arms, individual, comparisons, decision


def evaluate_all(folder, out):
    rows = read(folder)
    arms, individual, comparisons, decision = summarize(rows)
    out.mkdir(parents=True, exist_ok=False)
    for name, values in (
        ("cells", rows),
        ("frames", individual),
        ("arms", arms),
        ("comparisons", comparisons),
    ):
        score.save(out / (name + ".csv"), values)
    (out / "decision.json").write_text(
        json.dumps(decision, indent=2, allow_nan=False) + "\n"
    )
    return decision


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("input", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    print(json.dumps(evaluate_all(args.input, args.out), indent=2))
