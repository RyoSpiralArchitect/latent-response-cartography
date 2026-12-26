"""Score the fixed LRC-03C matched-pair design without model dependencies."""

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
import matched as panel
from matched import base, require
import score

SWAPS = ("keys", "answers")
PRIMARY = ("advantage", "blind_excess", "adjusted_difference", "ending_interaction")
MEANS = (
    "target_u",
    "other_abs_u",
    "advantage",
    "opposite_u",
    "target_JS",
    "other_JS",
    "target_abs_h",
    "other_abs_h",
    "residual",
)
RATE = (
    "correct_log",
    "correct_choice",
    "correct_top",
    "move",
    "adjusted",
    "adjusted_other",
    "adjusted_unseen",
    "B",
)


def source(folder):
    meta = json.loads((folder / "run.json").read_bytes())
    for name, value in dict(
        experiment="LRC-03C",
        panel_sha256=panel.PLAN,
        inputs_sha256=panel.INPUTS,
        step=143000,
        rows=panel.ROWS,
        max_allowed_logit_error=1e-8,
        weights_sha256=base.MODEL,
        tokenizer_sha256=base.TOKENIZER,
        lock_sha256=base.LOCK,
        device="cpu",
        threads=8,
        dtype="float64",
    ).items():
        require(meta[name] == value, "metadata " + name)
    expected = {
        (k, task, f"{d}_{order}_p", cd)
        for k, task, d, order, cd in product(
            (0, 43), panel.TASKS, (0, 4), panel.ORDERS, (0, 3)
        )
    }
    for c in meta["direct_checks"]:
        key = (c["frame"], c["task"], c["tag"], c["cd"])
        require(
            key in expected and 0 <= c["max_abs_logit_error"] <= 1e-8, "direct check"
        )
        expected.remove(key)
    require(not expected, "coverage")
    raw = folder / "readouts.csv"
    zipped = folder / "readouts.csv.gz"
    require(raw.is_file() != zipped.is_file(), "one raw file")
    h = hashlib.sha256()
    with raw.open("rb") if raw.is_file() else gzip.open(zipped, "rb") as f:
        for line in f:
            h.update(line)
            yield line.decode("ascii")
    require(h.hexdigest() == meta["readouts_sha256"], "digest")


def switches(mode):
    for group, initial, other in product((0, 1), (0, 3), range(4)):
        final = initial ^ (2 if mode == "keys" else 1)
        step = 1 - 2 * group
        yield group, (initial, other)[::step], (final, other)[::step]


def prediction(a, b):
    if a == b:
        return 0.5
    return float(a > b)


def side(plus, minus):
    """Use no assignment sign, group label or endpoint orientation here."""
    require(len(plus) == len(minus) == 2, "pair")
    delta = [(p["lo"] - q["lo"]) / 2 for p, q in zip(plus, minus, strict=True)]
    return dict(
        raw=(delta[0] - delta[1]) / 2,
        h=mean(delta),
        choice=sum(
            (p["lo"] > 0) - (p["lo"] < 0) != (q["lo"] > 0) - (q["lo"] < 0)
            for p, q in zip(plus, minus, strict=True)
        ),
        top=sum(p["top"] != q["top"] for p, q in zip(plus, minus, strict=True)),
    )


def contrast(target, other, signs, background):
    u = [sgn * w["raw"] for w, sgn in zip(target, signs, strict=True)]
    v = [abs(w["raw"]) for w in other]
    z = [abs(w["h"] - r["h"]) for w, r in zip(target, other, strict=True)]

    def exceeds(first, second):
        return int(all(a > b for a, b in zip(first, second, strict=True)))

    a = sum(abs(w["raw"]) for w in target)
    b = sum(v)
    out = dict(
        target_u=mean(u),
        other_abs_u=mean(v),
        advantage=mean(u) - mean(v),
        opposite_u=(target[0]["raw"] - target[1]["raw"]) / 2,
        target_abs_h=mean(abs(w["h"]) for w in target),
        other_abs_h=mean(abs(w["h"]) for w in other),
        residual=mean(z),
        correct_log=prediction(a, b),
        move=exceeds(u, [abs(w["h"]) for w in target]),
        adjusted=exceeds(u, z),
        adjusted_other=exceeds(v, z),
        adjusted_unseen=exceeds(
            u, [abs(w["h"] - d) for w, d in zip(target, background, strict=True)]
        ),
    )
    for field in ("choice", "top"):
        left = sum(r[field] for r in target)
        right = sum(r[field] for r in other)
        out["target_" + field] = left
        out["other_" + field] = right
        out["correct_" + field] = prediction(left, right)
    return out


def evaluate_pair(table, group, plus, minus, task, x, y):
    signs = (1, -1 if task == "opposed" else 1)
    target = []
    other = []
    background = []
    ranks = []
    lp = []
    ordered = []
    movements = []
    choices = [[], []]
    wins = [[], []]
    ties = top_ties = 0
    for ending, sign in zip("pq", signs, strict=True):
        p, q = table[plus, ending], table[minus, ending]
        a = group * 2
        b = 2 - a
        target.append(side(p[a : a + 2], q[a : a + 2]))
        other.append(side(p[b : b + 2], q[b : b + 2]))
        background.append(mean((p[j]["lo"] - q[j]["lo"]) / 2 for j in range(4, 10)))
        movements.extend(
            sign * sgn * (p[a + i]["lo"] - q[a + i]["lo"]) > 0
            for i, sgn in enumerate((1, -1))
        )
        for h, qs in enumerate((p, q)):
            orientation = sign * (1 - 2 * h)
            ordered.append(orientation * (qs[a]["lo"] - qs[a + 1]["lo"]) > 0)
            for i, token in enumerate((x, y)[::orientation]):
                r = qs[a + i]
                tag = "x" if token == x else "y"
                ranks.append(r["rank" + tag])
                lp.append(r["logp" + tag])
                choices[h].append((1 - 2 * i) * orientation * r["lo"] > 0)
                wins[h].append(r["top"] == token)
            ties += sum(r["lo"] == 0 for r in qs[:4])
            top_ties += sum(r["top"] == -1 for r in qs[:4])
    result = contrast(target, other, signs, background)
    require(result["move"] == all(movements), "individual sign identity")
    result.update(
        B=int(all(ordered)),
        toward=sum(movements),
        four=sum(all(v) for v in choices),
        four_top=sum(all(v) for v in wins),
        hits=sum(map(sum, wins)),
        pair_hits=sum(map(sum, choices)),
        ties=ties,
        top_ties=top_ties,
    )
    result["eight"] = int(result["four"] == 2)
    result["eight_top"] = int(result["four_top"] == 2)
    require(result["eight_top"] <= result["eight"] <= result["B"], "endpoint nesting")
    for slot, label in ((a, "target"), (b, "other")):
        result[label + "_JS"] = mean(
            table[state, "q"][slot + i]["js"] for state in (plus, minus) for i in (0, 1)
        )
    return result, ranks, lp


def read(folder):
    reader = csv.reader(source(folder))
    require(tuple(next(reader)) == panel.COLUMNS, "header")
    output = []
    rank_log = defaultdict(list)
    table = {}
    for x, y, batch in panel.batches(panel.manifest()):
        for i, (key, _) in enumerate(batch):
            r = score.read_one(next(reader, []), key, x, y, i >= 40)
            k, task, tag, ab, cd, name = key
            gap, order, ending = tag.split("_")
            table.setdefault(((ab, cd), ending), []).append(r)
        if cd != 3:
            continue
        require(
            len(table) == 32 and all(len(g) == 10 for g in table.values()),
            "full factorial",
        )
        for mode in SWAPS:
            for group, plus, minus in switches(mode):
                result, ranks, lp = evaluate_pair(table, group, plus, minus, task, x, y)
                arm = task, int(gap), mode
                rank_log[arm].extend(zip(ranks, lp, strict=True))
                output.append(
                    dict(
                        k=k,
                        task=task,
                        gap=int(gap),
                        order=order,
                        mode=mode,
                        group=group,
                        ab_plus=plus[0],
                        cd_plus=plus[1],
                        ab_minus=minus[0],
                        cd_minus=minus[1],
                        **result,
                    )
                )
        table.clear()
    require(
        next(reader, None) is None and not table and len(output) == 22528, "pair count"
    )
    return output, rank_log


def silent(rows):
    out = {}
    for variant, fields in (
        ("choice", ("choice",)),
        ("top", ("top",)),
        ("both", ("choice", "top")),
    ):
        group = [
            r
            for r in rows
            if all(r["target_" + f] + r["other_" + f] == 0 for f in fields)
        ]
        out["same_" + variant] = len(group)
        out["log_points_same_" + variant] = sum(r["correct_log"] for r in group)
        out["log_ties_same_" + variant] = sum(r["correct_log"] == 0.5 for r in group)
    return out


def decision(primary):
    require(set(primary) == set(PRIMARY), "four primary components")
    failed = [name for name in PRIMARY if primary[name]["low"] <= 0]
    return dict(
        task="opposed",
        gap=4,
        mode="keys",
        support=not failed,
        failed=failed,
        clusters=22,
        per_arm=1408,
        estimates=primary,
    )


def interval(v, draws):
    require(len(v) == 22 and len(draws) == 20000, "paired frames")
    boot = sorted(math.fsum(v[i] for i in d) / 22 for d in draws)
    loo = [mean(v[:i] + v[i + 1 :]) for i in range(22)]
    return dict(
        estimate=mean(v),
        low=boot[499],
        high=boot[19499],
        positive=sum(t > 0 for t in v),
        loo_min=min(loo),
        loo_max=max(loo),
    )


def summarize(rows, rank_log):
    groups = defaultdict(list)
    for r in rows:
        groups[r["task"], r["gap"], r["mode"], r["k"]].append(r)
    units = []
    summaries = []
    lookup = {}
    for task, gap, mode in product(panel.TASKS, panel.DIST, SWAPS):
        arm = (task, gap, mode)
        ident = dict(task=task, gap=gap, mode=mode)
        frames = [groups.pop((*arm, k)) for k in range(44)]
        require(all(len(f) == 32 for f in frames), "switches per frame")
        for unit in range(22):
            g = frames[2 * unit] + frames[2 * unit + 1]
            u = dict(
                **ident,
                unit=unit,
                **{name: mean(r[name] for r in g) for name in MEANS + RATE},
            )
            u["blind_excess"] = u["correct_log"] - 0.5
            u["adjusted_difference"] = u["adjusted"] - u["adjusted_other"]
            units.append(u)
            lookup[*arm, unit] = u
        block = [r for f in frames for r in f]
        stat = dict(**ident, pairs=len(block))
        for key in block[0]:
            if key in (
                "k",
                "task",
                "gap",
                "mode",
                "order",
                "group",
                "ab_plus",
                "cd_plus",
                "ab_minus",
                "cd_minus",
            ):
                continue
            stat[key] = (mean if key in MEANS else sum)(r[key] for r in block)
        stat.update(silent(block))
        for name in ("correct_log", "correct_choice", "correct_top"):
            stat[name + "_ties"] = sum(r[name] == 0.5 for r in block)
        obs = rank_log[arm]
        require(len(obs) == 11264, "target ranks")
        stat.update(
            median_rank=median(r[0] for r in obs), median_logp=median(r[1] for r in obs)
        )
        summaries.append(stat)
    require(not groups, "extra observations")
    for g in units:
        d, m, i = g["gap"], g["mode"], g["unit"]
        g["ending_interaction"] = (
            (
                lookup["opposed", d, m, i]["opposite_u"]
                - lookup["parallel", d, m, i]["opposite_u"]
            )
            if g["task"] == "opposed"
            else ""
        )
    rng = random.Random(2233)
    draws = [rng.choices(range(22), k=22) for _ in range(20000)]
    primary = {
        name: interval(
            [lookup["opposed", 4, "keys", i][name] for i in range(22)], draws
        )
        for name in PRIMARY
    }
    return summaries, units, decision(primary)


def evaluate(folder, out):
    rows, rank_log = read(folder)
    summaries, units, result = summarize(rows, rank_log)
    out.mkdir(parents=True, exist_ok=False)
    for key, table in (("switches", rows), ("summaries", summaries), ("units", units)):
        score.save(out / (key + ".csv"), table)
    (out / "decision.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    print(json.dumps(evaluate(args.folder, args.out), indent=2))
