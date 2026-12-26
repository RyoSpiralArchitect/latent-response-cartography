"""Post hoc comparison of initially unsuccessful cells. No change to the decision."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def tracked(r):
    return float(r["s_before"]) > 0 and float(r["adjusted_before"]) > 0


def both_away(r):
    # The affected candidate is X for half the cases and Y for the rest.
    sign = 1 if r["focus"] == "x" else -1
    return all(sign * float(r[k]) < 0 for k in ("A_before", "B_before"))


def totals(rows):
    return dict(
        cells=len(rows),
        gained=sum(int(r["raw_after"]) for r in rows),
        top=sum(int(r["top_both_after"]) for r in rows),
    )


def pair(rows, fixed):
    # Vary just the example order or just the assignment. Keep pairs only
    # when both initially failed and exactly one met the two sign conditions.
    pairs = defaultdict(list)
    for r in rows:
        pairs[r["frame"], r["side"], r["focus"], r[fixed]].append(r)
    counts = dict(tracked_only=0, other_only=0, both=0, neither=0)
    for entries in pairs.values():
        if len(entries) > 2:
            raise ValueError("duplicate comparison")
        if len(entries) == 2 and tracked(entries[0]) != tracked(entries[1]):
            a, b = sorted(entries, key=tracked, reverse=True)
            index = 2 * int(a["raw_after"]) + int(b["raw_after"])
            counts[("neither", "other_only", "tracked_only", "both")[index]] += 1
    return dict(pairs=sum(counts.values()), **counts)


def compare(rows):
    return dict(
        tracked=totals([r for r in rows if tracked(r)]),
        other=totals([r for r in rows if not tracked(r)]),
        same_assignment=pair(rows, "m"),
        same_order=pair(rows, "o"),
    )


def export(cases, out):
    with cases.open(newline="") as fp:
        rows = [r for r in csv.DictReader(fp) if not int(r["raw_before"])]
    away = [r for r in rows if both_away(r)]
    up = [r for r in away if float(r["D_logp_after"]) > float(r["D_logp_before"])]
    results = dict(
        initial_failures=compare(rows),
        both_away=compare(away),
        both_away_and_D_increased=compare(up),
        initial_failures_by_quartet=[
            compare([r for r in rows if int(r["quartet"]) == i]) for i in range(11)
        ],
    )
    with out.open("x") as fp:
        fp.write(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    export(Path(__file__).parent / "data/cases.csv", cli.parse_args().out)
