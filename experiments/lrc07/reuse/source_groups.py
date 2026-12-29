"""Link all 96 actions back to the data the bank-A estimator actually used."""

import argparse
from collections import Counter, defaultdict
import itertools
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_reuse as d
from plan_reuse import a, p, require
import audit07
import score07

TYPES = ("unchanged", "changed", "empty")


def source_groups():
    mask = a.est.word_mask(d.SOURCE)
    weights = a.est.load_weights(d.SOURCE / "estimates.csv")
    facts = defaultdict(list)
    for (i, f, arm, m, o, j), raw in a.est.read(d.SOURCE, "pairs.csv", a.r.PAIRS):
        if f >= 4 or arm != "map" or j == 8:
            continue
        pos, neg = map(float, raw[:2])
        up, un = map(int, raw[2:])
        facts[i, j].append((pos, neg, m * o, up, un))
    data = []
    for i in d.GROUPS:
        points = [facts[i, j] for j in range(8)]
        selected = [mask[i, j] for j in range(8)]
        estimates, vector = a.est.estimate(
            selected, [[r[:3] for r in col] for col in points]
        )
        require(
            list(zip(selected, estimates, vector, strict=True))
            == [iv[:3] for iv in weights[i, "A", "map"]],
            "active components",
        )
        used = [
            r
            for col, active in zip(points, selected, strict=True)
            if active
            for r in col
        ]
        binary = sum(x * y <= 0 for x, y, *_ in used)
        top = sum(u != v for x, y, s, u, v in used)
        failure = sum(x * y <= 0 or u != v for x, y, s, u, v in used)
        status = "empty" if not used else "changed" if failure else "unchanged"
        require(
            len(used) == 16 * sum(selected) and bool(used) == any(vector), "coverage"
        )
        data.append(
            dict(
                plane=i,
                status=status,
                used=sum(selected),
                source_pairs=len(used),
                binary_changed=binary,
                leader_changed=top,
                either=failure,
            )
        )
    require(
        Counter(z["status"] for z in data) == dict(unchanged=52, changed=25, empty=19),
        "membership",
    )
    return data


def aggregate(classes, where):
    counts = defaultdict(Counter)
    for z in audit07.rows(where, "groups"):
        k = (classes[int(z["plane"])], z["style"], z["mode"], z["method"], z["arm"])
        counts[k].update(
            {
                name: int(value)
                for name, value in z.items()
                if name not in ("plane", "style", "mode", "method", "arm")
            }
        )
        counts[k]["groups"] += 1
    result = []
    for s, fmt, mode, method, arm in itertools.product(
        TYPES, d.STYLES, d.MODES, d.METHODS, d.r.ARMS
    ):
        acc = counts.pop((s, fmt, mode, method, arm))
        require(
            acc["groups"] == list(classes.values()).count(s)
            and acc["pairs"] == 16 * acc["groups"],
            "group size",
        )
        result.append(
            dict(status=s, style=fmt, mode=mode, method=method, arm=arm, **acc)
        )
    require(not counts, "extra subgroup")
    return result


def examples(classes, where):
    index = {
        row["trial"]: row
        for row in audit07.rows(where, "labels")
        if classes[int(row["plane"])] == "unchanged"
        and row["style"] == "short"
        and row["arm"] == "map"
    }
    data = defaultdict(dict)
    for z in audit07.rows(where, "output"):
        if z["trial"] not in index or not z["method"].endswith("_read"):
            continue
        q = index[z["trial"]]
        pos, neg = float(z["lo_p"]), float(z["lo_n"])
        tp, tn, x, y, sign = map(
            int, (z["top_p"], z["top_n"], q["X"], q["Y"], q["polarity"])
        )
        counts = audit07.count(pos, neg, tp, tn, x, y, sign, 1)
        key = tuple(int(q[k]) for k in ("plane", "frame", "m", "o"))
        data[key][z["method"].split("_")[0]] = dict(
            L_p=pos,
            L_n=neg,
            top_p=tp,
            top_n=tn,
            js=float(z["js"]),
            X=x,
            Y=y,
            sign=sign,
            trial=int(z["trial"]),
            **counts,
        )
    require(
        len(data) == 52 * 16 and all(set(x) == set(d.MODES) for x in data.values()),
        "case coverage",
    )
    cases = {}
    for i, f, m, o in itertools.product(d.GROUPS, d.FRAMES, p.SIGNS, p.SIGNS):
        if classes[i] != "unchanged":
            continue
        modes = data[i, f, m, o]
        if modes["small"]["silent"]:
            for event in ("both_top", "top_reverse", "silent"):
                if modes["wide"][event]:
                    cases.setdefault(
                        event, dict(plane=i, frame=f, m=m, o=o, modes=modes)
                    )
    return cases


def record(out, old=d.DATA):
    out.mkdir(exist_ok=True, parents=True)
    records = source_groups()
    classes = {r["plane"]: r["status"] for r in records}
    score07.write(out / "source.csv", records)
    score07.write(out / "breakdown.csv", aggregate(classes, old))
    with (out / "cases.json").open("xb") as fp:
        fp.write(a.r.d.encode(examples(classes, old)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--source-only", action="store_true")
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.source_only:
        score07.write(args.out / "source.csv", source_groups())
    else:
        record(args.out)
