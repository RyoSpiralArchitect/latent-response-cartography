"""Post hoc. Separate common movement from assignment contrast under two re-pairings."""

import csv
import gzip
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spans
from spans import require
import score


def decompose(positive, negative, sign):
    """Two signed assignment contrasts and two per-query movements."""
    a, b = positive
    c, d = negative
    s1 = sign * (a - b) / 2
    s2 = sign * (d - c) / 2
    u = (s1 + s2) / 2
    v = (s1 - s2) / 2
    h = (a + b - c - d) / 4
    track = s1 > 0 and s2 > 0
    move = sign * (a - c) > 0 and sign * (d - b) > 0
    same = (a - c) * (b - d) > 0
    require(
        track == (u > abs(v)) and move == (u > abs(h)) and same == (abs(h) > abs(u)),
        "decomposition",
    )
    return dict(u=u, v=v, h=h, track=track, move=move, same=same)


def changes(block, target):
    # All keys are held fixed in the query, along with the entire rest of it.
    info = []
    for tag, sign in (("p", 1), ("q", -1)):
        plus = block[tag, 1]
        minus = block[tag, -1]
        u, v = (0, 1) if target == 0 else (1 + target, 5 + target)
        a = decompose((plus[u], plus[v]), (minus[u], minus[v]), sign)
        d = [(plus[i] - minus[i]) / 2 for i in range(2, 10)]
        if target == 0:
            refs = [mean(d[i] for i in range(8) if i % 4 != j) for j in range(4)]
        else:
            refs = [mean(d[i] for i in range(8) if i % 4 != target - 1)]
        h = a["h"]
        a.update(
            shift=mean(d),
            centered=a["u"] > abs(h - mean(d)),
            offsets=[a["u"] > abs(h - r) for r in refs],
        )
        info.append(a)

    def both(key):
        return all(r[key] for r in info)

    counts = dict(
        B=both("track"),
        all_move=both("move"),
        both_same=both("same"),
        B_same=both("same") and both("track"),
        B_move=both("track") and both("move"),
        n_toward=sum(r["move"] for r in info),
        n_same=sum(r["same"] for r in info),
        n_u_pos=sum(r["u"] > 0 for r in info),
        n_six=sum(
            a and b for a, b in zip(info[0]["offsets"], info[1]["offsets"], strict=True)
        ),
    )
    if not target:
        counts.update(
            n_shift_agree=sum(r["h"] * r["shift"] > 0 for r in info),
            all_centered=both("centered"),
            B_centered=both("track") and both("centered"),
        )
    return counts, info


def validate(positive, negative, mode, x, y):
    # Actual positions in the concatenated 8 examples of length ten.
    key = positive[0]
    d = int(key[2].split("_")[1][0])
    a, b = positive[1], negative[1]
    require(
        key[3] == 1 and negative[0][3] == -1 and key[5] == negative[0][5], "orientation"
    )
    diff = [i for i in range(len(a)) if a[i] != b[i]]
    expected = list(range(6 if mode == "answers" else 4 - d, 80, 10))
    require(diff == expected, "changes outside selected slots")
    items = {a[i] for i in diff}
    require(
        len(items) == 2
        and ((items == {x, y}) if mode == "answers" else items.isdisjoint({x, y})),
        "wrong exchange",
    )
    require(all(b[i] in items for i in diff), "not a swap")


def export(folder, out):
    groups = defaultdict(Counter)
    samples = defaultdict(list)
    with gzip.open(folder / "readouts.csv.gz", "rt", newline="") as fp:
        reader = csv.reader(fp)
        require(tuple(next(reader)) == spans.base.COLUMNS, "header")
        for x, y, batch in spans.batches(spans.manifest()):
            _, kind, arm = batch[0][0][:3]
            _, gap, order, _, _ = arm.split("_")
            index = {}
            for pos in batch:
                key = pos[0]
                rec = next(reader)
                require(rec[:6] == list(map(str, key)), "raw keys")
                _, _, tag, m, o, name = key
                index[tag[-1], m, o, name] = (pos, float(rec[6]))
            for mode in ("answers", "keys"):
                group = (kind, order, gap, mode)
                tab = groups[group]
                for o in (1, -1):
                    block = defaultdict(list)
                    for tag in "pq":
                        for name in spans.base.QUERIES:
                            pos, p = index[tag, 1, o, name]
                            neg, n = index[
                                tag, -1, o if mode == "answers" else -o, name
                            ]
                            validate(pos, neg, mode, x, y)
                            block[tag, 1].append(p)
                            block[tag, -1].append(n)
                    tab["pairs"] += 1
                    for j in range(5):
                        counts, sets = changes(block, j)
                        prefix = "D_" if j else ""
                        tab.update({prefix + k: v for k, v in counts.items()})
                        if j == 0:
                            samples[group].extend(sets)
        require(next(reader, None) is None, "trailing bytes")
    require(len(groups) == 192, "arms")
    with (folder / "exchange.csv").open(newline="") as fp:
        for r in csv.DictReader(fp):
            group = r["family"], r["schedule"], r["gap"]
            tab = groups[(*group, "answers")]
            require(
                tab["B"] == int(r["joint"])
                and tab["all_move"] == int(r["all_toward"])
                and tab["D_all_move"] == int(r["D_all_toward"]),
                "agreement with original pairing",
            )
    for group in groups:
        kind, order, gap, mode = group
        same = samples[kind, order, gap, "answers"]
        require(
            abs(mean(v["u"] for v in same) - mean(v["u"] for v in samples[group]))
            < 1e-10,
            "pairing invariant",
        )
    result = []
    for group, tab in groups.items():
        kind, order, gap, mode = group
        require(tab["pairs"] == 176 and len(samples[group]) == 352, "pair count")
        s = samples[group]
        row = dict(family=kind, schedule=order, gap=gap, exchange=mode, **tab)
        row.update(
            mean_u=mean(r["u"] for r in s),
            median_u=median(r["u"] for r in s),
            median_abs_v=median(abs(r["v"]) for r in s),
            median_abs_h=median(abs(r["h"]) for r in s),
            median_abs_residual=median(abs(r["h"] - r["shift"]) for r in s),
        )
        result.append(row)
    score.save(out, result)


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
