"""The prespecified 18 contrasts use the same fixed grid in every trial."""

import argparse
import csv
import itertools
import math
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as q
from plan import GRID, LIMIT, STYLES, require
from readings import panel

KEYS = (
    "angle_binary",
    "angle_leader",
    "aim_binary",
    "aim_leader",
    "use_turn",
    "use_split",
)
KINDS = tuple(itertools.product(STYLES, KEYS))
DRAWS = 20000
UNIT = 2 * len(GRID)
DEN = UNIT * 16
OUTPUTS = ("groups.csv", "effects.csv", "decision.json")


def target(lab, path):
    return (lab.X, lab.Y) if lab.sign(path) == 1 else (lab.Y, lab.X)


def hit(lab, path, row, leader):
    if leader:
        return int(row[2:4] == target(lab, path))
    s = lab.sign(path)
    return int(row.pos * s > 0 and row.neg * s < 0)


def score(lab, obs):
    dist = slope = leaders = same_ray = 0
    for tick in GRID:
        ref = obs["AB"][tick].state()
        match_h = obs["CD"][tick].state()
        match_theta = obs["ray"][tick].state()
        for j in (0, 1):
            dist += ref[j] != match_h[j]
            slope += ref[j] != match_theta[j]
            leaders += ref[j + 2] != match_h[j + 2]
            same_ray += ref[j + 2] != match_theta[j + 2]

    def change(path, leader):
        return hit(lab, path, obs[path][3 * LIMIT // 4], leader) - hit(
            lab, path, obs[path][LIMIT // 4], leader
        )

    def gain(path):
        start = hit(lab, path, obs[path][0], True)
        return sum(hit(lab, path, obs[path][j], True) - start for j in GRID)

    base = gain("arc")
    return (
        dist - slope,
        leaders - same_ray,
        UNIT * (change("aim", False) - change("sham", False)),
        UNIT * (change("aim", True) - change("sham", True)),
        2 * (base - gain("turn")),
        2 * (base - gain("split")),
    )


def bootstrap(columns, draws=DRAWS):
    """Fixed standard errors and maxima as in LRC-08, using this experiment's seed."""
    matrix = list(zip(*columns, strict=True))
    require(len(matrix) == 96 and len(columns) == 18 and draws >= 40, "family")
    sums = [sum(col) for col in columns]
    sigma = [
        math.sqrt(math.fsum((v - s / 96) ** 2 for v in col))
        for s, col in zip(sums, columns, strict=True)
    ]
    rng = random.Random(q.SEED)
    mx = []
    replicates = [[] for _ in sums]
    for _ in range(draws):
        sample = rng.choices(matrix, k=96)
        diff = 0.0
        for j, values in enumerate(zip(*sample, strict=True)):
            x = sum(values)
            replicates[j].append(x)
            if sigma[j] > 0:
                diff = max(diff, abs(x - sums[j]) / sigma[j])
        mx.append(diff)
    z = sorted(mx)[math.ceil(0.95 * draws) - 1]
    result = []
    div = 96 * DEN
    for j, (style, key) in enumerate(KINDS):
        samples = sorted(replicates[j])
        s, e = sums[j], sigma[j]
        lower = (s - z * e) / div
        upper = (s + z * e) / div
        result.append(
            dict(
                style=style,
                contrast=key,
                numerator=s,
                denominator=div,
                estimate=s / div,
                ci_low=samples[draws // 40] / div,
                ci_high=samples[-1 - draws // 40] / div,
                se=e / div,
                sim_low=lower,
                sim_high=upper,
            )
        )
    return z, result


def decide(rows):
    require([(r["style"], r["contrast"]) for r in rows] == list(KINDS), "family order")
    verdict = {}
    for name in ("angle", "aim", "use"):
        block = [r for r in rows if r["contrast"].startswith(name + "_")]
        require(len(block) == 6, "comparison")
        if all(r["se"] > 0 and r["sim_low"] > 0 for r in block):
            verdict[name] = "positive"
        elif all(r["se"] > 0 and r["sim_high"] < 0 for r in block):
            verdict[name] = "negative"
        else:
            verdict[name] = "withheld"
    return verdict


def write_csv(out, name, rows):
    with (out / name).open("x", encoding="ascii", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=rows[0].keys(), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)


def calculate(data, out):
    groups = {(i, s): [0] * len(KEYS) for i in range(96) for s in STYLES}
    counts = {k: 0 for k in groups}
    for lab, observed, _ in panel(data):
        idx = lab.plane, lab.style
        vals = score(lab, observed)
        if lab.zero:
            require(not any(vals), "fallback effect")
        counts[idx] += 1
        for j, value in enumerate(vals):
            groups[idx][j] += value
    rows = []
    for (i, s), values in groups.items():
        n = counts[i, s]
        require(n == 4 * q.FRAMES[s], "column count")
        rows.append(
            dict(
                plane=i,
                style=s,
                pairs=n,
                denominator=UNIT * n,
                **dict(zip(KEYS, values, strict=True)),
            )
        )
    columns = [
        [groups[i, s][KEYS.index(key)] * (16 // counts[i, s]) for i in range(96)]
        for s, key in KINDS
    ]
    z, contrasts = bootstrap(columns)
    verdict = dict(
        decision=decide(contrasts),
        seed=q.SEED,
        groups=96,
        draws=DRAWS,
        max_multiplier=z,
        family=len(KINDS),
    )
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out, OUTPUTS[0], rows)
    write_csv(out, OUTPUTS[1], contrasts)
    with (out / OUTPUTS[2]).open("xb") as fp:
        fp.write(q.encode(verdict))
    return verdict


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    opt = cli.parse_args()
    print(calculate(opt.data, opt.out))
