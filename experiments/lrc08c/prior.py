"""Descriptive reanalysis of archived LRC-08, using no responses from 08B or 08C."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
from itertools import groupby
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_c import q, require
from primary import write_csv
from lookback import CHAINS
from transitions import Pair

FILES = ("radii.csv", "cases.csv")
RADII = {"B": ("B_low", "B_unit", "B"), "D": ("D_low", "D", "D_high")}


def describe(values, goal, metric, original):
    """Sample each of two directions at three radii in increasing order."""

    def choices(setting):
        row = values[setting]
        if metric == "leader":
            return row[2:4]
        x, y = original
        return tuple(x if r > 0 else y if r < 0 else -1 for r in row[:2])

    def bits(seq):
        return "".join(str(int(choices(key) == goal)) for key in seq)

    b, d = (bits(RADII[k]) for k in ("B", "D"))
    ab, cd = (bits(CHAINS[p]) for p in ("AB", "CD"))
    require(ab[-1] == b[-1] and cd[-1] == d[1], "shared physical points")
    return dict(B_low_unit_high=b, D_low_unit_high=d, AB_five=ab, CD_five=cd)


def counts(s):
    b, d = s["B_low_unit_high"], s["D_low_unit_high"]
    result = Counter(
        pairs=1,
        original_gain=int(b[-1] < d[1]),
        original_loss=int(b[-1] > d[1]),
        all_gain=int(b == "000" and d == "111"),
        all_loss=int(b == "111" and d == "000"),
        fixed_B=int(len(set(b)) == 1),
        fixed_D=int(len(set(d)) == 1),
        fixed_both=int(len(set(b)) == len(set(d)) == 1),
    )
    for j, key in enumerate(("low", "unit", "high")):
        result[key + "_gain"] = int(b[j] < d[j])
        result[key + "_loss"] = int(b[j] > d[j])
    for p in ("AB", "CD"):
        u = s[p + "_five"]
        result[p + "_only_inside"] = int(u[0] == u[-1] == "0" and "1" in u)
        result[p + "_only_gap"] = int(u[0] == u[-1] == "1" and "0" in u)
    return result


def derive(out):
    labels, _, matched, focus = q.archive()
    totals = defaultdict(Counter)
    details = []
    with gzip.open(q.a.DATA / "output.csv.gz", "rt") as fp:
        for i, chunk in groupby(csv.DictReader(fp), key=lambda r: int(r["trial"])):
            lab = labels[i]
            if lab["arm"] != "map":
                continue
            style = lab["style"]
            x, y = int(lab["X"]), int(lab["Y"])
            goal = (x, y) if int(lab["polarity"]) == 1 else (y, x)
            response = {}
            for r in chunk:
                v = Pair(
                    float(r["lo_p"]),
                    float(r["lo_n"]),
                    int(r["top_p"]),
                    int(r["top_n"]),
                    float(r["js"]),
                )
                v.valid(x, y)
                require(r["method"] not in response, "duplicate prior measurement")
                response[r["method"]] = v
            require(set(response) == set(q.a.ACTIONS), "prior settings")
            scopes = (
                ["all"]
                + (["tracked"] if i in matched else [])
                + ([focus[i]] if i in focus else [])
            )
            for method in ("read", "turn"):
                values = {p.name: response[p.name + "_" + method] for p in q.a.GRID}
                for metric in ("leader", "binary"):
                    result = describe(values, goal, metric, (x, y))
                    summary = counts(result)
                    for scope in scopes:
                        totals[style, scope, method, metric].update(summary)
                    if i in focus or i in q.SPECIAL:
                        details.append(
                            dict(
                                trial=i,
                                group=focus.get(i, "-"),
                                method=method,
                                metric=metric,
                                **result,
                            )
                        )
    require(
        len(totals) == 24 and len(details) == 4 * len(set(focus) | set(q.SPECIAL)),
        "old panel",
    )
    rows = []
    for (style, scope, method, metric), v in sorted(totals.items()):
        require(
            v["pairs"] == dict(all=1536, tracked=807, B=8, D=42)[scope], "panel size"
        )
        require(
            v["all_gain"] <= v["original_gain"] and v["all_loss"] <= v["original_loss"],
            "crossed classification",
        )
        rows.append(dict(style=style, group=scope, method=method, metric=metric, **v))
    out.mkdir(exist_ok=True, parents=True)
    write_csv(out, FILES[0], rows)
    write_csv(out, FILES[1], details)
    return len(rows), len(details)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    print("LRC-08 existing rows", derive(cli.parse_args().out))
