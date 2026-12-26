"""Join the frozen discrete actions to literal queries and count actual model choices."""

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_words as w
import select_words as sel
from plan_words import h, p, require
import analyze06
from stats06 import ratios
import read06

METHODS = (*sel.READERS, "oracle")
SEED = 207073000


def rows_csv(file):
    with file.open("r", encoding="ascii", newline="") as fp:
        return list(csv.DictReader(fp))


def labels(plan, f, cell, style):
    # Reconstruct the true key orientation from its two actual occurrences.
    seq = w.stem(plan, f, cell, style)
    stride = len(w.STYLES[style]) + 3
    x, y = plan["frames"][f]["names"][:2]
    true = plan["keys"][2 * plan["target"] + int(plan["flip"] < 0)]
    answers = [
        seq[j + stride - 2] for j in range(0, len(seq), stride) if seq[j] == true
    ]
    require(
        len(answers) == 2
        and set(answers) <= {x, y}
        and (answers[0] == answers[1]) == (cell[0] == "map"),
        "assigned key",
    )
    sign = 1 if answers[0] == x else -1
    require(sign == cell[1] * cell[2], "assignment direction")
    return sign * (plan["frames"][f]["split_sign"] if cell[0] == "split" else 1)


def audit_support(raw, obj, groups, styles):
    valid = sel.masks(raw)
    require(set(valid) == set(groups), "support groups")
    rows = sel.reading(raw, "support", sel.CAL)
    for i in groups:
        plan = w.design(obj, i)
        for style, f, cell in itertools.product(styles, range(4), w.CELLS):
            true = labels(plan, f, cell, style)
            for mode, j in itertools.product(w.MODES, range(8)):
                row = next(rows)
                require(
                    row[:-2] == list(map(str, (i, style, f, *cell, true, mode, j))),
                    "support order or sign",
                )
    require(next(rows, None) is None, "support rows")
    return valid


def selections(file, groups, styles, obj):
    data = {}
    rows = iter(rows_csv(file))
    for i in groups:
        plan = w.design(obj, i)
        for style in sorted(styles):
            for name in sel.READERS:
                z = next(rows)
                require(
                    (int(z["group"]), z["style"], z["method"]) == (i, style, name),
                    "choice ID",
                )
                used, j, pole = int(z["returned"]), int(z["index"]), int(z["direction"])
                require(
                    used in (0, 1) and 0 <= j < 8 and pole in (1, -1), "choice values"
                )
                data[i, style, name] = used, j, pole
            data[i, style, "oracle"] = 1, plan["target"], plan["flip"]
    require(next(rows, None) is None, "choice rows")
    return data


def matches(pair, direction, target, x, y):
    # Preserve the actual two one-prompt preferences and the two unconstrained leaders.
    a, b, u, v = pair
    if direction == -1:
        a, b, u, v = b, a, v, u
    if target == -1:
        x, y = y, x
        a, b = -a, -b
    return dict(
        binary=int(a > 0) + int(b < 0),
        both=int(a > 0 > b),
        reverse=int(b > 0 > a),
        top=int(u == x) + int(v == y),
        top_both=int(u == x and v == y),
        top_reverse=int(v == x and u == y),
        reversed_top=int(v == x) + int(u == y),
        rank=int(a - b > 2e-7),
        same=int(a * b > 0 and u == v),
    )


def evaluation(raw, groups, styles, obj, choices, valid):
    source = sel.reading(raw, "test", sel.TEST)
    records = []
    for i in groups:
        plan = w.design(obj, i)
        for style in styles:
            for f, cell in itertools.product(range(4, 8), w.CELLS):
                x, y = plan["frames"][f]["names"][:2]
                truth = labels(plan, f, cell, style)
                pairs = []
                for j in range(8):
                    row = next(source)
                    require(
                        row[:7] == list(map(str, (i, style, f, *cell, j))), "test list"
                    )
                    a, b = map(float, row[7:9])
                    u, v = map(int, row[9:])
                    require(
                        math.isfinite(a)
                        and math.isfinite(b)
                        and min(u, v) >= 0
                        and max(u, v) < 50304,
                        "test readouts",
                    )
                    pairs.append((a, b, u, v))
                for method in METHODS:
                    used, index, orientation = choices[i, style, method]
                    records.append(
                        dict(
                            group=i,
                            style=style,
                            frame=f,
                            arm=cell[0],
                            m=cell[1],
                            o=cell[2],
                            method=method,
                            returned=used,
                            available=int(valid[i][plan["target"]]),
                            axis=int(used and index == plan["target"]),
                            foil=int(used and index == plan["foil"]),
                            exact=int(
                                used
                                and index == plan["target"]
                                and orientation == plan["flip"]
                            ),
                            opposite=int(
                                used
                                and index == plan["target"]
                                and orientation != plan["flip"]
                            ),
                            **matches(pairs[index], orientation, truth, x, y),
                        )
                    )
    require(next(source, None) is None, "test rows")
    return records


def aggregate(records, groups, styles):
    grouped = {}
    cols = (
        "binary",
        "both",
        "reverse",
        "top",
        "top_both",
        "top_reverse",
        "reversed_top",
        "rank",
        "same",
    )
    for row in records:
        idx = row["group"], row["style"], row["method"], row["arm"]
        if idx not in grouped:
            grouped[idx] = dict(
                **{
                    n: row[n]
                    for n in (
                        "group",
                        "style",
                        "method",
                        "arm",
                        "returned",
                        "available",
                        "axis",
                        "foil",
                        "exact",
                        "opposite",
                    )
                },
                lists=0,
                **dict.fromkeys(cols, 0),
            )
        data = grouped[idx]
        data["lists"] += 1
        for col in cols:
            data[col] += row[col]
    require(
        len(grouped) == len(groups) * len(styles) * len(METHODS) * 2
        and all(r["lists"] == 16 for r in grouped.values()),
        "group sizes",
    )
    return grouped


def summary(grouped, groups, styles):
    for style, method, arm in itertools.product(styles, METHODS, ("map", "split")):
        selected = [grouped[i, style, method, arm] for i in groups]
        yield dict(
            style=style,
            method=method,
            arm=arm,
            groups=len(groups),
            **{
                name: sum(row[name] for row in selected)
                for name in selected[0]
                if name not in ("group", "style", "method", "arm")
            },
        )


def choose(rows):
    by = {(r["style"], r["method"]): r for r in rows if r["arm"] == "map"}
    scores = []
    for j, style in enumerate(w.STYLES):
        near, blind = by[style, "near"], by[style, "blind"]
        net = sum(near[k] - blind[k] for k in ("binary", "top"))
        scores.append((net, near["exact"], -j, style))
    return dict(style=max(scores)[-1], sums={row[-1]: row[0] for row in scores})


def decision(grouped, groups, style, draws=20000):
    names = [
        "exact",
        "exact_vs_split",
        "binary",
        "binary_vs_blind",
        "binary_vs_split",
        "binary_vs_inconsistent",
        "top_vs_reverse",
        "top_vs_blind",
        "top_vs_split",
        "top_vs_inconsistent",
        "top_both_vs_reverse",
    ]
    values = []
    n = 0
    for i in groups:
        ns, bs, ss = (
            grouped[i, style, key, "map"] for key in ("near", "blind", "split")
        )
        flip = grouped[i, style, "near", "split"]
        n += ns["returned"]
        values.append(
            [
                32,
                32 * ns["exact"],
                32 * (ns["exact"] - ss["exact"]),
                ns["binary"],
                *(ns["binary"] - k["binary"] for k in (bs, ss, flip)),
                ns["top"] - ns["reversed_top"],
                *(ns["top"] - k["top"] for k in (bs, ss, flip)),
                2 * (ns["top_both"] - ns["top_reverse"]),
            ]
        )
    result = ratios(values, names, SEED, draws)
    estimates = result["estimates"]
    for name in ("exact", "exact_vs_split", "top_both_vs_reverse"):
        estimates[name]["count"] //= 2 if name == "top_both_vs_reverse" else 32
        estimates[name]["denominator"] = len(groups) * (
            16 if name == "top_both_vs_reverse" else 1
        )
    conditions = {
        name: estimates[name]["ci95"][0] > {"exact": 1 / 16, "binary": 0.5}.get(name, 0)
        for name in names
    }
    conditions["coverage"] = n >= 60
    recovered = (
        conditions["coverage"] and conditions["exact"] and conditions["exact_vs_split"]
    )
    binary = recovered and all(conditions[k] for k in names if k.startswith("binary"))
    leader = recovered and all(conditions[k] for k in names if k.startswith("top"))
    return dict(
        style=style,
        returned=n,
        recovered=recovered,
        binary=binary,
        leader=leader,
        gates=conditions,
        **result,
    )


def calculate(
    support, evaluation_path, predictions, out, obj, pilot, styles, draws=20000
):
    groups = w.PILOT if pilot else w.TEST
    for path in {support, evaluation_path}:
        meta = json.loads((path / "run.json").read_bytes())
        for name, value in meta["sha256"].items():
            require(read06.digest(path, name) == value, "raw file hash")
    valid = audit_support(support, obj, groups, styles)
    choices = selections(predictions, groups, styles, obj)
    records = evaluation(evaluation_path, groups, styles, obj, choices, valid)
    grouped = aggregate(records, groups, styles)
    counts = list(summary(grouped, groups, styles))
    analyze06.save(out / "reading.csv", records)
    analyze06.save(out / "groups.csv", list(grouped.values()))
    analyze06.save(out / "summary.csv", counts)
    result = choose(counts) if pilot else decision(grouped, groups, styles[0], draws)
    result["selected_sha256"] = p.base.digest(predictions)
    with (out / ("winner.json" if pilot else "decision.json")).open("xb") as fp:
        fp.write(h.d.encode(result))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("pilot", "apply"))
    cli.add_argument("raw", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    pilot = args.stage == "pilot"
    selected = "pilot" if pilot else "calibrate"
    styles = (
        tuple(w.STYLES)
        if pilot
        else (json.loads((args.raw / "pilot/winner.json").read_bytes())["style"],)
    )
    print(
        calculate(
            args.raw / selected,
            args.raw / args.stage,
            args.raw / selected / "selected.csv",
            args.out,
            w.manifest(),
            pilot,
            styles,
        )
    )
