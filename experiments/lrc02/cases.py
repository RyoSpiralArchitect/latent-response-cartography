"""Export the 2,112 primary comparisons in paired, directly inspectable form."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel as p
import score


def comparisons(root):
    plan = p.manifest()
    cells = score.read(root, plan)
    for k, name, x, y, layout in p.panels(plan):
        if name not in p.PAIRS:
            continue
        f = plan["frames"][k]
        for j, focus in enumerate(("x", "y")):
            before, after = "merge_" + focus, "both_" + focus
            groups = []
            for arm in (before, after):
                group = {mo: cells[k, name, arm, *mo] for mo in p.CELLS}
                score.block(group)
                groups.append(group)
            for m, o in p.CELLS:
                a, b = (group[m, o] for group in groups)
                d = score.change(a, b, focus)
                row = dict(
                    quartet=k // p.REPS,
                    frame=k,
                    side=name,
                    focus=focus,
                    m=m,
                    o=o,
                    key_a=f["keys"][0],
                    key_b=f["keys"][1],
                    x=x,
                    y=y,
                    demo=f["demo"],
                    prefix_before=layout[before][1],
                    prefix_after=layout[after][1],
                    merged_id=f["merged"][j + (2 if name == "right" else 0)],
                )
                for time, r in (("before", a), ("after", b)):
                    for field in ("A", "B", "s", "h", "adjusted", "raw", "top_both"):
                        row[field + "_" + time] = r[field]
                    row["D_logp_" + time] = r["logp" + focus]
                for field in (
                    "gain",
                    "loss",
                    "tracked_gain",
                    "dominance_swap",
                    "top_changed",
                    "delta_controlled",
                ):
                    row[field] = d[field]
                yield row


def export(root, path):
    rows = list(comparisons(root))
    p.require(len(rows) == 2112, "incorrect number of pairs")
    score.save(path, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    export(p.HERE / "data", cli.parse_args().out)
