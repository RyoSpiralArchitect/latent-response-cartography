"""Rebuild per-edge records, separate one-input scores, optional comparisons and decision."""

import argparse
import csv
import itertools
import json
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score06 as sc
import read06
from score06 import p, d, h, require


def save(file, rows):
    with file.open("x", encoding="ascii", newline="") as fp:
        out = csv.DictWriter(fp, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def summarize(rows, choices):
    for q, k in itertools.product(p.GAPS, h.STEPS):
        prompts = [r for r in choices if (r["q"], r["k"]) == (q, k)]
        obj = {
            name: sum(r[name] for r in prompts) for name in ("prompts", "binary", "top")
        }
        panel = [r for r in rows if (r["q"], r["k"]) == (q, k)]
        by_edge = {
            (r["plane"], r["edge"])
            for r in rows
            if r["k"] == 7 - k and r["q"] == q and r["eligible"]
        }
        eligible = [r for r in panel if r["eligible"]]
        for name, sub in (
            ("all", panel),
            ("eligible", eligible),
            ("common", [r for r in eligible if (r["plane"], r["edge"]) in by_edge]),
            ("unchanged", [r for r in eligible if r["unchanged"]]),
            ("strict", [r for r in eligible if r["strict"]]),
        ):
            if k == 0 and name == "common":
                continue
            fields = [
                "axis",
                "positive",
                "success",
                "unsigned",
                "split",
                "split_positive",
                "stable",
                *(
                    f"{b}_map_{what}"
                    for b in p.BANKS
                    for what in ("axis", "success", "unsigned", "single")
                ),
            ]
            amps = [r[b + "_map_Gc"] for b in p.BANKS for r in sub]
            yield dict(
                q=q,
                k=k,
                subset=name,
                edges=len(sub),
                planes=len({r["plane"] for r in sub}),
                **{f: sum(r[f] for r in sub) for f in fields},
                median_js=median(r["js"] for r in sub) if sub else "",
                median_G=median(amps) if sub else "",
                median_G_per_h=median(amps) * (2**k) if sub else "",
                **(obj if name == "all" else {key: "" for key in obj}),
            )


def calculate(loc, out, plan=None, draws=20000):
    if plan is None:
        plan = h.manifest()
    meta = json.loads((loc / "run.json").read_bytes())
    for name in ("solo.csv", "context.csv"):
        require(read06.digest(loc, name) == meta["sha256"][name], "raw hash")
    solo = d.solo_table(loc / "solo.csv", d.N, h.STEPS)
    rows = []
    choices = []
    for i, table in read06.panels(loc):
        for q, k in itertools.product(p.GAPS, h.STEPS):
            choices.extend(sc.binary(table, plan, i, q, k))
            for e in range(4):
                rows.append(sc.classify(table, plan, solo, i, e, q, k))
    require(len(rows) == d.N * 4 * len(p.GAPS) * len(h.STEPS), "incomplete table")
    out.mkdir(exist_ok=True, parents=True)
    save(out / "edges.csv", rows)
    save(out / "choices.csv", choices)
    save(out / "summary.csv", list(summarize(rows, choices)))
    result = sc.decision(rows, draws)
    with (out / "decision.json").open("xb") as fp:
        fp.write(d.encode(result))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("loc", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    print(calculate(args.loc, args.out))
