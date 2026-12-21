"""Exploratory order counts and per-query readouts. Neither affects a decision."""

import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import median


def export(source, out):
    values = defaultdict(dict)
    individual = defaultdict(list)
    with gzip.open(source, "rt", newline="") as fp:
        for r in csv.DictReader(fp):
            task, first, t = r["arm"].split("_")
            if task == "single":
                continue
            key = (r["family"], task, r["k"], first, r["o"], int(r["m"]))
            values[key][t, r["query"]] = float(r["lo"])
            if r["query"] in ("a", "b"):
                m = int(r["m"])
                if task == "opposed" and t == "q":
                    m = -m
                suffix = "x" if (r["query"] == "a") == (m == 1) else "y"
                rank = int(r["rank" + suffix])
                individual[r["family"], task].append(
                    (rank == 1 and int(r["top"]) != -1, float(r["logp" + suffix]), rank)
                )
    groups = defaultdict(list)
    for (kind, task, frame, first, o, m), L in values.items():

        def ordered(a, b):
            p = m * (L["p", a] - L["p", b])
            q = m * (L["q", a] - L["q", b])
            return p > 0 and (q < 0 if task == "opposed" else q > 0)

        hit = ordered("a", "b")
        sham = sum(ordered(f"d{i}", f"d{i + 4}") for i in range(4))
        groups[kind, task].append(((frame, first, o), hit, sham))
    with out.open("x", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            [
                "kind",
                "task",
                "prompts",
                "ordered",
                "assignment_pairs",
                "both_assignments_ordered",
                "sham_pairs",
                "sham_ordered",
                "queries",
                "target_top",
                "median_target_logp",
                "median_target_rank",
            ]
        )
        for (kind, task), rows in groups.items():
            flipped = defaultdict(list)
            for pair, hit, _ in rows:
                flipped[pair].append(hit)
            if len(flipped) != 176 or any(
                len(flags) != 2 for flags in flipped.values()
            ):
                raise ValueError("unbalanced assignment pairs")
            hits, logp, ranks = zip(*individual[kind, task], strict=True)
            if len(hits) != 1408:
                raise ValueError("missing individual queries")
            writer.writerow(
                [
                    kind,
                    task,
                    len(rows),
                    sum(hit for _, hit, _ in rows),
                    len(flipped),
                    sum(all(flags) for flags in flipped.values()),
                    4 * len(rows),
                    sum(v for _, _, v in rows),
                    len(hits),
                    sum(hits),
                    median(logp),
                    median(ranks),
                ]
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    export(Path(__file__).parent / "data/readouts.csv.gz", cli.parse_args().out)
