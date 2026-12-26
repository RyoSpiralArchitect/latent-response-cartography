"""Descriptive tables specified separately in checks.md. No changes to the decision."""

import argparse
import csv
import itertools
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, fmean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze05
from score05 import interval, p, require, resamples

FILES = {
    "screen.csv",
    "route.csv",
    "ring.csv",
    "comparisons.csv",
    "leads.csv",
    "surface.csv",
    "geometry.csv",
}


def read(folder, stem):
    with (folder / (stem + ".csv")).open(newline="") as fp:
        return list(csv.DictReader(fp))


def screening(rows):
    for q, label in itertools.product(
        p.GAPS, ("different", "near", "far", "uncertain", "all")
    ):
        subset = [r for r in rows if int(r["q"]) == q and label in (r["word"], "all")]
        for role in ("cross", "hold"):
            matched = [
                r for r in subset if (r["axis"] == r["edge"]) == (role == "cross")
            ]

            def count(check):
                return sum(check(r) for r in matched)

            def planes(check):
                return len({r["plane"] for r in matched if check(r)})

            record = dict(
                q=q,
                word=label,
                relation=role,
                n=len(matched),
                planes=planes(lambda r: True),
            )
            for stage in ("A", "B", "replicated"):
                for kind in (
                    ("same", "opposite", "inactive", "scale")
                    if stage != "replicated"
                    else (
                        "same",
                        "opposite",
                        "A_inactive",
                        "A_scale",
                        "B_inactive",
                        "B_scale",
                        "transfer",
                    )
                ):
                    record[f"{stage}_{kind}"] = count(lambda r: r[stage] == kind)
            for name in (
                "candidate",
                "case",
                "retained",
                "via_midpoint",
                "oriented",
                "robust",
            ):
                record[name] = count(lambda r: r[name] == "1")
                record[name + "_planes"] = planes(lambda r: r[name] == "1")
            for kind in ("same", "opposite"):
                record["stable_" + kind] = count(
                    lambda r: r["robust"] == "1" and r["replicated"] == kind
                )
            for bank, flag in itertools.product(
                ("A", "B"), ("weak", "control", "scatter", "ok")
            ):
                record[f"endpoints_{bank}_{flag}"] = sum(
                    r["status_" + bank + str(i)] == flag
                    for r in matched
                    for i in (1, 2)
                )
            yield record


def routes(rows):
    table = defaultdict(list)
    for r in rows:
        k = tuple(int(r[key]) for key in ("plane", "q", "left", "right"))
        table[k].append(r)
    for (i, q, left, right), items in sorted(table.items()):
        require(len(items) == 2, "projection comparison")
        cross, hold = sorted(items, key=lambda r: r["axis"] != r["edge"])
        require(
            cross["axis"] == cross["edge"]
            and hold["axis"] != hold["edge"]
            and all(cross[k] == hold[k] for k in ("top1", "top2", "word", "js")),
            "same endpoints",
        )
        pair = (cross["replicated"], hold["replicated"])
        if not set(pair) <= {"same", "opposite"}:
            label = "unresolved"
        elif pair == ("opposite", "same"):
            label = "cross_only"
        elif pair == ("same", "opposite"):
            label = "hold_only"
        else:
            label = "twice_" + pair[0]
        aligned = all(r["oriented"] == "1" for r in items)
        robust = all(r["robust"] == "1" for r in items)
        yield dict(
            plane=i,
            q=q,
            left=left,
            right=right,
            word=cross["word"],
            top1=cross["top1"],
            top2=cross["top2"],
            js=cross["js"],
            axis=cross["axis"],
            cross=pair[0],
            hold=pair[1],
            pattern=label,
            oriented=int(aligned),
            both_robust=int(robust),
            robust_oriented=int(robust and aligned),
        )


def ring(rows, draws):
    # Rotate the chart, not the measured inputs. x is the coordinate used for the answer.
    points = defaultdict(lambda: defaultdict(list))
    for row in rows:
        a = row["axis"]
        other = "w" if a == "u" else "u"
        i, q, v = (int(row[k]) for k in ("plane", "q", "point"))
        points[q, p.side(v, a), p.side(v, other)][i].append(row)
    for q in p.GAPS:
        for x, y in [
            (1, 0),
            (1, 1),
            (0, 1),
            (-1, 1),
            (-1, 0),
            (-1, -1),
            (0, -1),
            (1, -1),
        ]:
            grouped = points[q, x, y]
            require(
                len(grouped) == p.N
                and all(len(items) == 16 for items in grouped.values()),
                "ring coverage",
            )
            values = [fmean(float(r["map"]) for r in grouped[j]) for j in range(p.N)]
            flat = list(itertools.chain.from_iterable(grouped.values()))
            scores = {
                k: (sum(int(r[k]) for r in flat) if x else None)
                for k in ("binary", "tops", "ties")
            }
            yield dict(
                q=q,
                active_sign=x,
                other_sign=y,
                familiar=int(not (x * y)),
                **interval(values, draws),
                abs_map=fmean(abs(float(r["map"])) for r in flat),
                abs_split=fmean(abs(float(r["split"])) for r in flat),
                abs_flat=fmean(abs(float(r["flat"])) for r in flat),
                queries=(len(flat) * 4 if x else 0),
                **scores,
            )


def comparisons(rows, draws):
    data = {
        (int(r["q"]), r["arm"], r["relation"], int(r["plane"]), r["mode"]): r
        for r in rows
    }
    for q, arm, role in itertools.product(p.GAPS, p.ARMS, ("cross", "hold")):
        records = {}
        for m in p.MODES:
            records[m] = [data[q, arm, role, i, m] for i in range(p.N)]
        for a, b in (("pc", "random"), ("aligned", "pc"), ("h7", "h2")):
            pairs = list(zip(records[a], records[b], strict=True))
            if a != "h7":
                require(
                    all(x["median_step"] == y["median_step"] for x, y in pairs),
                    "matched lengths",
                )
            diff = [float(x["E"]) - float(y["E"]) for x, y in pairs]
            row = dict(
                q=q, arm=arm, relation=role, first=a, second=b, **interval(diff, draws)
            )
            for name in ("abs_change", "JS"):
                delta = [float(x[name]) - float(y[name]) for x, y in pairs]
                row[name + "_difference"] = fmean(delta)
                row[name + "_larger"] = sum(d > 0 for d in delta)
            yield row


def leads(sol):
    totals = Counter()
    for row in sol:
        for k in ("top1", "top2"):
            totals[int(row["bos"]), int(row[k])] += 1
    # Each corner belongs to two edges.
    for (bos, token), n in sorted(
        totals.items(), key=lambda z: (z[0][0], -z[1], z[0][1])
    ):
        require(n % 2 == 0, "corner count")
        yield dict(bos=bos, top=token, vertices=n // 2, total=p.N * 4)


def surfaces(sol, pairs):
    by_key = {(t["plane"], t["edge"], t["left"], t["bos"]): t for t in sol}
    for q, bos, criterion in itertools.product(
        p.GAPS, (0, 1), ("word", "near01", "near10", "no_margin")
    ):
        c = Counter()
        for row in pairs:
            if int(row["q"]) != q:
                continue
            t = by_key[row["plane"], row["edge"], row["left"], str(bos)]
            label = t[criterion]
            c[label, "all"] += 1
            if row["robust"] == "1":
                c[label, row["replicated"]] += 1
        for label in ("different", "near", "far", "uncertain"):
            yield dict(
                q=q,
                bos=bos,
                criterion=criterion,
                label=label,
                edges=c[label, "all"] // 2,
                units=c[label, "all"],
                robust_same=c[label, "same"],
                robust_opposite=c[label, "opposite"],
            )


def geometry(sol, swaps):
    for bos, m in itertools.product(("0", "1"), p.MODES):
        units = [r for r in sol if r["bos"] == bos]
        changed = [r for r in swaps if r["bos"] == bos and r["mode"] == m]
        yield dict(
            bos=bos,
            mode=m,
            edges=len(units),
            directed=len(changed),
            distance=median(float(r["distance"]) for r in units),
            share=median(float(r["share"]) for r in units),
            above_half=sum(float(r["share"]) > 0.5 for r in units),
            step=median(float(r["step"]) for r in changed),
            js=median(float(r["js"]) for r in changed),
            js_partner=median(float(r["js_partner"]) for r in changed),
            nearer_source=sum(float(r["js"]) < float(r["js_partner"]) for r in changed),
            keep=sum(int(r["stay"]) for r in changed),
            arrive=sum(int(r["arrive"]) for r in changed),
        )


def run(folder, out):
    draws = resamples()
    pairs = read(folder, "pairs")
    sol = read(folder, "solo_edges")
    detail = {
        "screen": list(screening(pairs)),
        "route": list(routes(pairs)),
        "ring": list(ring(read(folder, "responses"), draws)),
        "comparisons": list(comparisons(read(folder, "units"), draws)),
        "leads": list(leads(sol)),
        "surface": list(surfaces(sol, pairs)),
        "geometry": list(geometry(sol, read(folder, "solo_moves"))),
    }
    result = json.loads((folder / "decision.json").read_bytes())
    for q in p.GAPS:
        require(
            sum(t["robust_oriented"] for t in detail["route"] if t["q"] == q)
            == result[str(q)]["cross"]["oriented_robust"]["edges"],
            "route total",
        )
    require({k + ".csv" for k in detail} == FILES, "tables")
    for name, rows in detail.items():
        analyze05.table(out / (name + ".csv"), rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.folder, args.out)
