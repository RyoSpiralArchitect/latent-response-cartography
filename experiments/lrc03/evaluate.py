"""Frozen LRC-03 estimands and decision. Standard library only."""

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
import gap
from gap import base, require
import score

PRIMARY = ("J", "joint_minus_D", "joint_minus_reverse")
INDEX = ("k", "family", "task", "mode", "probe", "first", "m", "o")
NBOOT = 20000


def cell(key, p, q, x, y):
    k, kind, arm, m, o, _ = key
    task, mode, probe, first, test = arm.split("_")
    require(test == "p", "first fragment")
    item = dict(
        k=k, family=kind, task=task, mode=mode, probe=probe, first=first, m=m, o=o
    )
    right = -m if task == "opposed" else m
    a = score.cell(p, x, y, m, o)
    b = score.cell(q, x, y, right, o)
    mask = 0
    d_raw = 0
    for j in range(4):
        u, v = m * p[2 + j]["lo"], m * p[6 + j]["lo"]
        left, r = right * q[2 + j]["lo"], right * q[6 + j]["lo"]
        if u > v and left > r:
            mask |= 1 << j
        d_raw += int(u > 0 > v and left > 0 > r)
    item.update(
        p_a=a["A"],
        p_b=a["B"],
        q_a=b["A"],
        q_b=b["B"],
        s_p=a["s"],
        s_q=b["s"],
        s=(a["s"] + b["s"]) / 2,
        control=(a["sham"] + b["sham"]) / 2,
        ordered=int(min(a["s"], b["s"]) > 0),
        reverse=int(max(a["s"], b["s"]) < 0),
        order_1nat=int(min(a["s"], b["s"]) >= 1),
        D_mask=mask,
        D_ordered=mask.bit_count(),
        D_four=d_raw,
        four=a["raw"] * b["raw"],
        strong=a["strong"] * b["strong"],
        top=a["top_both"] * b["top_both"],
        hits=a["top_hits"] + b["top_hits"],
        tie=int(a["tie"] or b["tie"]),
        changed=sum(v != w for v, w in zip(a["winners"], b["winners"], strict=True)),
        js=mean(b["js"]),
    )
    item["J"] = item["s"] - item["control"]
    require(item["top"] <= item["four"] <= item["ordered"], "nested events")
    for tag, queries, sign in (("p", p, m), ("q", q, right)):
        for name, row, z in zip(
            ("a", "b"), queries[:2], ("x", "y")[::sign], strict=True
        ):
            item[tag + name + "_lp"] = row["logp" + z]
            item[tag + name + "_rank"] = row["rank" + z]
    return item


def source(folder):
    meta = json.loads((folder / "run.json").read_text())
    for key, v in dict(
        panel_sha256=gap.PLAN,
        inputs_sha256=gap.INPUTS,
        step=143000,
        rows=gap.ROWS,
        experiment="LRC-03",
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
        (k, kind, f"{task}_{mode}_0_p_p")
        for k, kind, task, mode in product((0, 43), gap.KINDS, gap.TASKS, gap.MODES)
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
    with opener as f:
        for line in f:
            h.update(line)
            yield line.decode("ascii")
    require(h.hexdigest() == meta["readouts_sha256"], "readouts digest")


def read(folder):
    records = csv.reader(source(folder), strict=True)
    require(tuple(next(records)) == base.COLUMNS, "header")
    output = []
    for x, y, batch in gap.batches(gap.manifest()):
        rows = [
            score.read_one(next(records, []), key, x, y, i >= 40)
            for i, (key, _) in enumerate(batch)
        ]
        for idx in range(0, 40, 10):
            output.append(
                cell(
                    batch[idx][0], rows[idx : idx + 10], rows[40 + idx : 50 + idx], x, y
                )
            )
    require(next(records, None) is None and len(output) * 20 == gap.ROWS, "coverage")
    return output


def frame(rows):
    require(len(rows) == 16, "16 cells per frame")
    tab = {(r["probe"], r["first"], r["m"], r["o"]): r for r in rows}
    pairs = [
        (tab[p, t, 1, o], tab[p, t, -1, o]) for p, t, o in product("01", "pq", (1, -1))
    ]

    def both(field):
        return sum(a[field] * b[field] for a, b in pairs)

    out = {k: rows[0][k] for k in ("k", "family", "task", "mode")}
    for key in (
        "ordered",
        "reverse",
        "order_1nat",
        "four",
        "strong",
        "top",
        "hits",
        "tie",
        "D_ordered",
        "D_four",
        "changed",
    ):
        out[key] = sum(r[key] for r in rows)
    d_joint = sum((a["D_mask"] & b["D_mask"]).bit_count() for a, b in pairs)
    out.update(
        joint=both("ordered"),
        joint_reverse=both("reverse"),
        joint_D=d_joint,
        joint_four=both("four"),
        joint_top=both("top"),
        joint_minus_D=(both("ordered") - d_joint / 4) / 8,
        joint_minus_reverse=(both("ordered") - both("reverse")) / 8,
    )
    for key in ("s", "control", "J", "js"):
        out[key] = mean(r[key] for r in rows)
    return out


def describe(rows, frames):
    require(len(frames) == 44 and len(rows) == 704, "arm size")
    total = dict(
        family=rows[0]["family"],
        task=rows[0]["task"],
        mode=rows[0]["mode"],
        cells=len(rows),
        pairs=len(rows) // 2,
    )
    for key in (
        "ordered",
        "reverse",
        "order_1nat",
        "four",
        "strong",
        "top",
        "hits",
        "tie",
        "D_ordered",
        "D_four",
        "changed",
        "joint",
        "joint_reverse",
        "joint_D",
        "joint_four",
        "joint_top",
    ):
        total[key] = sum(f[key] for f in frames)
    for key in ("s", "control", "J", "js", "joint_minus_D", "joint_minus_reverse"):
        total[key] = mean(r[key] for r in frames)
    for key in ("lp", "rank"):
        total["median_" + key] = median(
            r[v + "_" + key] for r in rows for v in ("pa", "pb", "qa", "qb")
        )
    total["frames_joint"] = sum(r["joint"] > 0 for r in frames)
    total["frames_four"] = sum(r["four"] > 0 for r in frames)
    return total


def interval(values, draws):
    require(len(values) == 44, "frame count")
    bs = sorted(math.fsum(values[j] for j in ids) / 44 for ids in draws)
    loo = [mean(values[:i] + values[i + 1 :]) for i in range(44)]
    return dict(
        estimate=mean(values),
        low=bs[499],
        high=bs[19499],
        positive=sum(x > 0 for x in values),
        loo_min=min(loo),
        loo_max=max(loo),
    )


def decide(estimates):
    failed = []
    for kind, key in product(("tail_fragment", "tail_ascii"), PRIMARY):
        if estimates[kind][key]["low"] <= 0:
            failed.append([kind, key])
    return dict(
        primary=list(PRIMARY),
        support=not failed,
        failed=failed,
        frames=44,
        cells_per_arm=704,
        pairs_per_arm=352,
        estimates=estimates,
    )


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["family"], row["task"], row["mode"], row["k"]].append(row)
    summaries = []
    individual = []
    lookup = {}
    for kind, task, mode in product(gap.KINDS, gap.TASKS, gap.MODES):
        items = [groups.pop((kind, task, mode, k)) for k in range(gap.N)]
        ff = [frame(g) for g in items]
        individual.extend(ff)
        lookup[kind, task, mode] = ff
        summaries.append(describe([r for g in items for r in g], ff))
    require(not groups, "extra cells")
    rng = random.Random(2203)
    draws = [rng.choices(range(gap.N), k=gap.N) for _ in range(NBOOT)]
    estimates = {}
    comparisons = []
    for kind in gap.KINDS:
        target = lookup[kind, "opposed", "fresh"]
        estimates[kind] = {k: interval([f[k] for f in target], draws) for k in PRIMARY}
        for ref in ("adjacent", "same", "switch"):
            control = lookup[kind, "opposed", ref]
            for key, denom in (("joint", 8), ("four", 16), ("J", 1), ("top", 16)):
                delta = [
                    (r[key] - s[key]) / denom
                    for r, s in zip(target, control, strict=True)
                ]
                comparisons.append(
                    dict(
                        family=kind, reference=ref, metric=key, **interval(delta, draws)
                    )
                )
    return summaries, individual, comparisons, decide(estimates)


def evaluate(folder, out):
    rows = read(folder)
    summaries, individual, comparisons, decision = summarize(rows)
    out.mkdir(parents=True, exist_ok=False)
    for name, values in (
        ("cells", rows),
        ("frames", individual),
        ("arms", summaries),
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
    print(json.dumps(evaluate(args.input, args.out), indent=2))
