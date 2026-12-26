"""Secondary LRC-03C readouts from stored rows. No token ID enters the confidence score."""

import csv
import gzip
import random
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assess
from matched import require
import score

SCALES = (0.001, 0.01, 0.1, 1.0)
METHODS = ("odds", *(str(z) for z in SCALES), "confidence")


def strength(values):
    """For each group, two columns by two endings by two keys."""
    return sum(abs((a - b) - (c - d)) for (a, b), (c, d) in zip(*values, strict=True))


def classify(left, right, metric):
    # The caller supplies only the two groups of scalars for a given metric.
    def calc(group):
        if metric in ("odds", "confidence"):
            return strength(group)
        step = float(metric)
        rounded = [
            [[round(v / step) for v in endpoint] for endpoint in assignment]
            for assignment in group
        ]
        return strength(rounded)

    a, b = calc(left), calc(right)
    return (a > b) - (a < b)


def collect(folder):
    tables = defaultdict(dict)
    with gzip.open(folder / "readouts.csv.gz", "rt", newline="") as fp:
        for r in csv.DictReader(fp):
            if r["query"] not in ("a", "b", "c", "d"):
                continue
            d, order, t = r["tag"].split("_")
            tab = tables[r["task"], d, r["k"], order]
            key = (r["state_ab"], r["state_cd"], t, r["query"])
            require(key not in tab, "duplicate")
            tab[key] = float(r["lo"]), float(r["logptop"])
    require(
        len(tables) == 704 and all(len(g) == 128 for g in tables.values()), "full data"
    )
    samples = defaultdict(list)
    with (folder / "switches.csv").open(newline="") as fp:
        for r in csv.DictReader(fp):
            t, d, k, m = r["task"], r["gap"], r["k"], r["mode"]
            tab = tables[t, d, k, r["order"]]
            states = ((r["ab_plus"], r["cd_plus"]), (r["ab_minus"], r["cd_minus"]))
            label = 1 - 2 * int(r["group"])
            silent = not any(
                int(r[name])
                for name in ("target_choice", "other_choice", "target_top", "other_top")
            )

            def matrix(keys, col):
                return [
                    [[tab[a, b, ending, item][col] for item in keys] for ending in "pq"]
                    for a, b in states
                ]

            odds = (matrix("ab", 0), matrix("cd", 0))
            confidence = (matrix("ab", 1), matrix("cd", 1))
            margin = abs(strength(odds[0]) - strength(odds[1]))
            ref = classify(*odds, "odds") * label
            require((ref + 1) / 2 == float(r["correct_log"]), "raw readout match")
            for metric in METHODS:
                win = (
                    classify(*(confidence if metric == "confidence" else odds), metric)
                    * label
                )
                stable = metric not in ("confidence", "odds") and margin > 8 * float(
                    metric
                )
                require(not stable or ref == win, "rounding bound")
                samples[t, int(d), m, metric].append((int(k) // 2, win, silent, stable))
    return samples


def export(folder, out):
    groups = collect(folder)
    rng = random.Random(2233)
    draws = [rng.choices(range(22), k=22) for _ in range(20000)]
    rows = []
    for task, gap, mode, metric in product(
        ("opposed", "parallel"), (0, 1, 2, 4), assess.SWAPS, METHODS
    ):
        g = groups.pop((task, gap, mode, metric))
        require(len(g) == 1408, "arm")
        for subset in ("all", "unchanged"):
            z = [r for r in g if r[2] or subset == "all"]
            n = len(z)
            wins = sum(w > 0 for _, w, _, _ in z)
            ties = sum(w == 0 for _, w, _, _ in z)
            stable = (
                sum(r[3] for r in z) if metric not in ("odds", "confidence") else ""
            )
            row = dict(
                task=task,
                gap=gap,
                mode=mode,
                metric=metric,
                subset=subset,
                n=n,
                wins=wins,
                ties=ties,
                losses=n - wins - ties,
                stable=stable,
                accuracy=(wins + ties / 2) / n if n else "",
                low="",
                high="",
                above_half="",
            )
            if (task, gap, mode, subset) == ("opposed", 4, "keys", "all"):
                v = [mean((w + 1) / 2 for k, w, _, _ in g if k == i) for i in range(22)]
                stats = assess.interval(v, draws)
                require(
                    abs(stats["estimate"] - row["accuracy"]) < 1e-12, "equal weight"
                )
                row.update(
                    low=stats["low"],
                    high=stats["high"],
                    above_half=sum(t > 0.5 for t in v),
                )
            rows.append(row)
    require(not groups, "extra condition")
    score.save(out, rows)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
