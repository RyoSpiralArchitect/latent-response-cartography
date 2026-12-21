"""Exploratory comparison of the two assignments. Added after inspecting LRC-03."""

import argparse
import csv
import gzip
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path


def describe(plus, minus, task):
    """The order here is aP, bP, aQ, bQ. Values always point from Y to X."""
    targets = (1, -1, -1, 1) if task == "opposed" else (1, -1, 1, -1)

    def ordered(seq, sign):
        return all(sign * targets[i] * (seq[i] - seq[i + 1]) > 0 for i in (0, 2))

    changes = [s * (a - b) for s, a, b in zip(targets, plus, minus, strict=True)]
    values = plus + minus
    return dict(
        joint=ordered(plus, 1) and ordered(minus, -1),
        all_toward=min(changes) > 0,
        all_away=max(changes) < 0,
        moved=sum(d > 0 for d in changes),
        no_choice_change=all(p * q > 0 for p, q in zip(plus, minus, strict=True)),
        all_X=min(values) > 0,
        all_Y=max(values) < 0,
        both_four=all(
            s * a > 0 > s * b for s, a, b in zip(targets, plus, minus, strict=True)
        ),
    )


def export(folder, out):
    groups = defaultdict(Counter)
    with gzip.open(folder / "readouts.csv.gz", "rt", newline="") as fp:
        source = csv.DictReader(fp)
        while rows := list(islice(source, 80)):
            if len(rows) != 80:
                raise ValueError("truncated assignment group")
            values = defaultdict(dict)
            for r in rows:
                task, mode, probe, first, t = r["arm"].split("_")
                key = r["k"], r["family"], task, mode, probe, first, r["o"]
                values[key][int(r["m"]), t, r["query"]] = float(r["lo"])
            if len(values) != 2:
                raise ValueError("unexpected batch")
            for (_, kind, task, mode, probe, _, _), odds in values.items():
                if len(odds) != 40:
                    raise ValueError("incomplete pair")
                group = (kind, task, mode, probe if probe not in ("0", "1") else "both")
                tab = groups[group]
                for i in range(5):
                    a, b = ("a", "b") if i == 0 else (f"d{i - 1}", f"d{i + 3}")
                    logs = [
                        [odds[m, t, j] for t in "pq" for j in (a, b)] for m in (1, -1)
                    ]
                    d = describe(*logs, task)
                    if i:
                        tab["D_pairs"] += 1
                        tab["D_all_toward"] += d["all_toward"]
                        tab["D_all_away"] += d["all_away"]
                        continue
                    tab["pairs"] += 1
                    tab.update(d)
                    tab["moved_" + str(d["moved"])] += 1
                    if d["joint"]:
                        for field in (
                            "all_toward",
                            "no_choice_change",
                            "all_X",
                            "all_Y",
                        ):
                            tab["joint_" + field] += d[field]
                        tab["joint_constant_toward"] += (
                            d["all_X"] or d["all_Y"]
                        ) and d["all_toward"]
    with (folder / "arms.csv").open(newline="") as fp:
        for r in csv.DictReader(fp):
            if "mode" in r:
                key = r["family"], r["task"], r["mode"], "both"
            else:
                key = r["family"], "opposed", r["d"] + "x" + r["q"], r["order"]
            g = groups[key]
            if (g["pairs"], g["joint"], g["both_four"]) != tuple(
                int(r[k]) for k in ("pairs", "joint", "joint_four")
            ):
                raise ValueError("assignment reconstruction mismatch")
    with out.open("x", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        fields = sorted(
            {k for g in groups.values() for k in g} | {f"moved_{j}" for j in range(5)}
        )
        writer.writerow(["family", "task", "gap", "schedule", *fields])
        for key, g in groups.items():
            writer.writerow([*key, *(int(g[f]) for f in fields)])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    export(args.folder, args.out)
