"""Second stage, after freezing the estimates. Read held-out responses and the labels."""

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import estimate_rot as est
from estimate_rot import dot, sign, r, p, d, require
import read06
from stats06 import avg, interval, ratio


def truth(loc):
    columns = {}
    for (i, key, _), v in est.read(loc, "targets.csv", r.COORDS):
        columns.setdefault((i, key), []).append(float(v[0]))
    require(all(abs(dot(v, v) - 1) < 1e-11 for v in columns.values()), "unit vector")
    require(
        all(abs(dot(columns[i, "d"], columns[i, "e"])) < 1e-11 for i in range(r.N)),
        "axis orthogonality",
    )
    return columns


def inspect_slots(plan, i, f, arm, m, o):
    """Infer the polarity independently of the observer, from actual demonstration slots."""
    fr = p.frame(plan, i, f)
    ids = p.templates(fr, "u", arm, m, o)
    answer = [
        (1 if ids[j + 3] == fr["names"][0] else -1)
        for j in range(2, 96, 8)
        if ids[j] == -5
    ]
    require(
        len(answer) == 2 and (answer[0] == answer[1]) == (arm == "map"), "assignment"
    )
    return answer[0] * (fr["split_sign"] if arm == "split" else 1)


def audit(loc, plan, weights):
    mask = est.word_mask(loc)
    groups = {}
    signs = {}
    for (i, f, arm, m, o, j), (pos, neg) in est.responses(loc):
        label = (i, f, arm, m, o)
        if label not in signs:
            signs[label] = inspect_slots(plan, *label)
        bucket = groups.setdefault((i, p.BANKS[f // 4], arm, j), [[], []])
        bucket[0].append(pos * signs[label])
        bucket[1].append(neg * signs[label])
    hold = {}
    for (i, b, arm, j), (pos, neg) in groups.items():
        require(len(pos) == len(neg) == 16, "repeated measurements")
        diff = (math.fsum(pos) - math.fsum(neg)) / 32
        if j == 8:
            hold[i, b, arm] = diff
        else:
            ok, g, _, _ = weights[i, b, arm][j]
            expected = diff if mask[i, j] else 0
            require(
                ok == mask[i, j] and abs(g - expected) < 1e-11, "independent recovery"
            )
    return hold


def agreement(x, y):
    return int(sign(x) != 0 and sign(x) == sign(y))


def by_plane(weights, truths, hold, i):
    target = truths[i, "d"]
    nuisance = truths[i, "e"]
    nxt = truths[(i + 1) % r.N, "d"]
    z = truths[i, "z"]

    def coefs(bank, arm):
        return [v[2] for v in weights[i, bank, arm]]

    enabled = [v[0] for v in weights[i, "A", "map"]]
    result = {"plane": i, "eligible": sum(enabled)}
    correct = []
    for b in p.BANKS:
        main = coefs(b, "map")
        split = coefs(b, "split")
        successes = [
            agreement(g, val)
            for (_, g, _, _), val in zip(weights[i, b, "map"], target, strict=True)
        ]
        correct.append(successes)
        for key, value in dict(
            hits=sum(successes),
            cos=dot(main, target),
            split=dot(split, target),
            advantage=dot(main, target) - abs(dot(split, target)),
            nuisance=dot(main, nuisance),
            next=dot(main, nxt),
            norm=math.sqrt(dot(main, main)),
        ).items():
            result[b + "_" + key] = value
    a = coefs("A", "map")
    predicted = dot(a, z)
    actual = dot(target, z)
    response = hold[i, "B", "map"]
    result.update(
        both=sum(x * y for x, y in zip(*correct, strict=True)),
        between=dot(a, coefs("B", "map")),
        predict_z=predicted,
        d_z=actual,
        G_z=response,
        z_sign=agreement(predicted, actual),
        z_response=agreement(predicted, response),
    )
    return result


def summarize(rows, draws=20000):
    require(len(rows) == 96, "groups")
    seed = 206065000
    rng = random.Random(seed)
    values = ["A_cos", "B_cos", "A_advantage", "B_advantage"]
    counts = ["A_hits", "B_hits"]

    def stats(sample):
        n = sum(row["eligible"] for row in sample)
        return {
            **{k: ratio(sum(row[k] for row in sample), n) for k in counts},
            **{k: avg(row[k] for row in sample) for k in values},
        }

    full = stats(rows)
    samples = {name: [] for name in full}
    for _ in range(draws):
        for name, val in stats(rng.choices(rows, k=len(rows))).items():
            samples[name].append(val)
    cis = {name: interval(col) for name, col in samples.items()}
    enabled = sum(row["eligible"] for row in rows)
    represented = sum(row["eligible"] >= 4 for row in rows)
    gates = {"coverage": enabled >= 384 and represented >= 64}
    for name, pair in cis.items():
        limit = 0.5 if name in counts else (0.3 if name.endswith("_cos") else 0)
        gates[name] = pair is not None and pair[0] > limit
    additional = {
        k: sum(row[k] for row in rows)
        for k in ("both", "A_hits", "B_hits", "z_sign", "z_response")
    }
    means = {
        k: avg(row[k] for row in rows)
        for k in (
            "between",
            "A_split",
            "B_split",
            "A_nuisance",
            "B_nuisance",
            "A_next",
            "B_next",
        )
    }
    return dict(
        supported=all(gates.values()),
        gates=gates,
        eligible=enabled,
        represented=represented,
        estimates=full,
        ci95=cis,
        groups=len(rows),
        draws=draws,
        seed=seed,
        empty=samples["A_hits"].count(None),
        extra_counts=additional,
        extra_means=means,
    )


def score(loc, estimates, out, plan, draws=20000):
    weights = est.load_weights(estimates)
    meta = json.loads((loc / "run.json").read_bytes())
    for name in r.FILES:
        require(read06.digest(loc, name) == meta["sha256"][name], "raw hash")
    hold = audit(loc, plan, weights)
    truth_table = truth(loc)
    rows = [by_plane(weights, truth_table, hold, i) for i in range(r.N)]
    result = summarize(rows, draws)
    result["estimates_sha256"] = p.base.digest(estimates)
    with (out / "groups.csv").open("x", encoding="ascii", newline="") as fp:
        w = csv.DictWriter(fp, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with (out / "decision.json").open("xb") as fp:
        fp.write(d.encode(result))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("raw", type=Path)
    cli.add_argument("estimates", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    print(score(args.raw, args.estimates, args.out, r.manifest()))
