"""Regenerate all primary LRC-05 tables and decision records from measured rows."""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import effects05 as effects
import read05
import score05 as sc
from score05 import p, require

FILES = {
    "solo_edges.csv",
    "solo_moves.csv",
    "responses.csv",
    "assignment.csv",
    "gates.csv",
    "pairs.csv",
    "choices.csv",
    "units.csv",
    "effects.csv",
    "heads.csv",
    "decision.json",
}


def table(path, rows):
    with path.open("x", encoding="ascii", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(folder, out):
    plan = p.manifest()
    out.mkdir(parents=True, exist_ok=False)
    responses = []
    assignment = []
    pairs = []
    behavior = []
    solo_edges = []
    solo_moves = []
    units = []
    for i, solo, task in read05.panels(folder, plan):
        scores = sc.functions(i, plan, task)
        responses.extend(
            dict(plane=i, frame=f, q=q, axis=a, point=v, **row)
            for (f, q, a, v), row in scores.items()
        )
        assignment.extend(sc.assignment(i, scores))
        pairs.extend(sc.edge_rows(i, solo, scores))
        behavior.extend(effects.behaviors(i, task, plan))
        edges, moves = effects.solo_effects(i, solo)
        solo_edges.extend(edges)
        solo_moves.extend(moves)
        units.extend(effects.per_plane(i, plan, task))
    draws = sc.resamples()
    stats, passed = sc.gates(assignment, draws)
    decisions = sc.decisions(pairs, passed)
    interventions, heads = effects.aggregate(units, draws)
    for key, rows in [
        ("solo_edges", solo_edges),
        ("solo_moves", solo_moves),
        ("responses", responses),
        ("assignment", assignment),
        ("gates", stats),
        ("pairs", pairs),
        ("choices", behavior),
        ("units", units),
        ("effects", interventions),
        ("heads", heads),
    ]:
        table(out / (key + ".csv"), rows)
    (out / "decision.json").write_text(
        json.dumps(decisions, indent=2, allow_nan=False) + "\n"
    )
    require({x.name for x in out.iterdir()} == FILES, "derived files")
    return decisions


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("folder", "out"):
        cli.add_argument(arg, type=Path)
    print(json.dumps(run(**vars(cli.parse_args())), indent=2))
