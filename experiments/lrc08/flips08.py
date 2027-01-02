"""Post hoc endpoint transitions. A small net change could hide gains and losses."""

import argparse
from collections import Counter, defaultdict
import itertools
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit08
from audit08 import ensure
import plan08 as a
import score07
import secondary08 as extra


def changes(before, after, truth):
    return dict(
        changed=int(before != after),
        gain=int(before != truth and after == truth),
        loss=int(before == truth and after != truth),
        other=int(before != after and truth not in (before, after)),
    )


def choices(row, answers):
    def picked(side):
        val = float(row["lo_" + side])
        return answers[0] if val > 0 else answers[1] if val < 0 else None

    return dict(
        binary=(picked("p"), picked("n")), leader=(int(row["top_p"]), int(row["top_n"]))
    )


def generate(src, out):
    labels = {r["trial"]: r for r in audit08.rows(src, "labels") if r["arm"] == "map"}
    inventory = {
        (r["style"], r["method"], r["setting"]): r
        for r in audit08.rows(src, "summary")
        if r["arm"] == "map"
    }
    edges = list(itertools.combinations(a.PRIMARY, 2))
    # Non-overlapping polar comparisons. Include every length and angle contrast.
    edges.extend((x, y) for _, _, x, y in extra.comparisons() if (x, y) not in edges)
    counts = defaultdict(Counter)
    stream = itertools.groupby(audit08.rows(src, "output"), lambda x: x["trial"])
    for trial, obs in stream:
        if trial not in labels:
            continue
        row = labels[trial]
        answers = int(row["X"]), int(row["Y"])
        truth = answers[:: audit08.polarity(row)]
        table = {r["method"]: choices(r, answers) for r in obs}
        ensure(table.keys() == a.ACTIONS.keys(), "endpoint inventory")
        for method, (x, y) in itertools.product(a.METHODS, edges):
            for metric in ("binary", "leader"):
                dest = counts[row["style"], method, metric, x, y]
                for left, right, answer in zip(
                    table[x + "_" + method][metric],
                    table[y + "_" + method][metric],
                    truth,
                    strict=True,
                ):
                    dest.update(changes(left, right, answer))
                    dest["queries"] += 1
    rows = []
    for (style, method, metric, x, y), z in sorted(counts.items()):
        before, after = (int(inventory[style, method, k][metric]) for k in (x, y))
        ensure(
            z["queries"] == 3072
            and z["changed"] == z["gain"] + z["loss"] + z["other"]
            and after - before == z["gain"] - z["loss"],
            "endpoint margins",
        )
        rows.append(
            dict(style=style, method=method, metric=metric, start=x, end=y, **z)
        )
    ensure(len(rows) == len(edges) * 12, "complete endpoint comparisons")
    score07.write(out / "changes.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    args = cli.parse_args()
    generate(args.data, args.data)
