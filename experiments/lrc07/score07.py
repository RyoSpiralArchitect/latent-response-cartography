"""LRC-07a scoring after blind decoding. Rejoin randomized trial IDs with demonstrations."""

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan07 as a
import decode07
from plan07 import require, p, r, est
from stats06 import avg, ratios
import read06

METHODS = tuple(sorted(["center", *a.SLOTS]))
BOTH = ("turn", "next", "split_read", "inconsistent")
SEED = 207071000


def rows(file, header):
    with file.open("r", encoding="ascii", newline="") as fp:
        reader = csv.reader(fp)
        require(tuple(next(reader)) == header, "schema " + file.name)
        for row in reader:
            require(len(row) == len(header), "record " + file.name)
            yield row


def verify_actions(loc, weights):
    from score_rot import truth

    target = truth(a.OLD / "rotation/data")
    iterator = rows(loc / "actions.csv", a.CONTROL)
    for i in range(a.N):
        expected = a.actions(weights, i)
        expected["repeat"] = target[i, "d"]
        require(
            abs(est.dot(expected["read"], expected["turn"])) < 1e-12,
            "action orthogonality",
        )
        for method in sorted(a.SLOTS):
            for j in range(8):
                idx, name, k, value = next(iterator)
                require(
                    (int(idx), name, int(k), float(value))
                    == (i, method, j, expected[method][j]),
                    "action mismatch",
                )
    require(next(iterator, None) is None, "extra actions")


def join(loc, bits, plan):
    actual = rows(loc / "output.csv", a.OUTPUT)
    predicted = rows(bits, decode07.HEADER)
    labels = rows(loc / "labels.csv", a.LABELS)
    order = a.trials()
    table = {}
    for trial in range(a.TOTAL):
        key, i, f, arm, m, o, polarity, x, y = next(labels)
        i, f, m, o, target, x, y = map(int, (i, f, m, o, polarity, x, y))
        fr = a.frame(plan, i, f)
        cell = arm, m, o
        require(
            int(key) == order[i, f, cell] == trial and [x, y] == fr["names"][:2],
            "trial metadata",
        )
        require(target == a.answers(fr, cell), "true answer")
        for name in METHODS:
            z, method, left, right, top_p, top_n, distance = next(actual)
            label, ident, bit, bp, bn = next(predicted)
            require((z, method) == (label, ident) == (key, name), "row labels")
            left, right, distance = map(float, (left, right, distance))
            top_p, top_n, bit, bp, bn = map(int, (top_p, top_n, bit, bp, bn))
            require(
                all(math.isfinite(v) for v in (left, right, distance))
                and 0 <= distance < 0.694
                and all(0 <= idx < 50304 for idx in (top_p, top_n)),
                "output",
            )
            if name == "center":
                require(
                    left == right and top_p == top_n and distance == 0, "center alias"
                )
            g = (left - right) / 2
            require(
                bit == int(g > 1e-7) - int(g < -1e-7)
                and bp == int(left > 0) - int(left < 0)
                and bn == int(right > 0) - int(right < 0),
                "blind result",
            )
            c1, c2 = int(target == bp), int(-target == bn)
            t1, t2 = (
                int(top_p == (x if target == 1 else y)),
                int(top_n == (y if target == 1 else x)),
            )
            table[i, f, arm, m, o, name] = dict(
                trial=trial,
                hit=int(bit == target),
                tie=int(bit == 0),
                binary=c1 + c2,
                both=c1 * c2,
                reverse=int(bp == -target and bn == target),
                leader=t1 + t2,
                both_top=t1 * t2,
                same_binary=int(bp == bn),
                same_top=int(top_p == top_n),
                silent=int(bp == bn and top_p == top_n),
                g=g,
                aligned=target * g,
                js=distance,
            )
    require(
        len(table) == a.TOTAL * len(METHODS)
        and all(next(it, None) is None for it in (actual, predicted, labels)),
        "unexpected rows",
    )
    return table


def summarize(table):
    for arm, name in itertools.product(a.ARMS, METHODS):
        pool = [v for key, v in table.items() if key[-1] == name and key[2] == arm]
        n = len(pool)
        require(n == a.TOTAL // 2, "lists")
        out = {
            what: sum(v[what] for v in pool)
            for what in (
                "hit",
                "tie",
                "binary",
                "both",
                "reverse",
                "leader",
                "both_top",
                "same_binary",
                "same_top",
                "silent",
            )
        }
        yield dict(
            arm=arm,
            method=name,
            lists=n,
            **out,
            silent_hit=sum(v["silent"] * v["hit"] for v in pool),
            mean_g=avg(v["aligned"] for v in pool),
            median_g=median(v["aligned"] for v in pool),
            median_js=median(v["js"] for v in pool),
        )


def compare(table, extra=""):
    for i in range(a.N):
        for f, (m, o) in itertools.product(range(a.FRAMES), r.CELLS):
            base = table[i, f, "map", m, o, "read" + extra]
            for method in (*BOTH, "strongest", "small", "repeat"):
                control = (
                    table[i, f, "split", m, o, "read" + extra]
                    if method == "inconsistent"
                    else table[
                        i,
                        f,
                        "map",
                        m,
                        o,
                        method + extra if method != "repeat" else method,
                    ]
                )
                yield dict(
                    plane=i,
                    frame=f,
                    bank="U" if extra else "L",
                    trial=base["trial"],
                    control=method,
                    control_trial=control["trial"],
                    hit=base["hit"],
                    compare_hit=control["hit"],
                    binary=base["binary"],
                    compare_binary=control["binary"],
                    advantage=base["aligned"] - control["aligned"],
                )


def results_by_group(table, extra=""):
    byplane = list(compare(table, extra))
    for i in range(a.N):
        group = [z for z in byplane if z["plane"] == i]
        base = [
            v
            for (u, _, arm, _, _, name), v in table.items()
            if u == i and name == "read" + extra and arm == "map"
        ]
        require(len(base) == 16, "group size")
        result = dict(
            plane=i,
            bank="U" if extra else "L",
            n=len(base),
            hits=sum(v["hit"] for v in base),
            binary=sum(v["binary"] for v in base),
            gain=sum(v["aligned"] for v in base) / len(base),
            silent=sum(v["silent"] for v in base),
        )
        for name in (*BOTH, "strongest", "small", "repeat"):
            z = [row for row in group if row["control"] == name]
            require(len(z) == 16, "paired comparisons")
            result["decoded_" + name] = sum(v["hit"] - v["compare_hit"] for v in z)
            result["binary_" + name] = sum(v["binary"] - v["compare_binary"] for v in z)
        yield result


def decide(groups, draws=20000):
    require(len(groups) == a.N and all(z["n"] == 16 for z in groups), "complete groups")

    def test(name, controls, mult):
        columns = [name] + [name + "_" + k for k in controls]
        rows = [
            [
                mult * z["n"],
                z["hits" if name == "decoded" else "binary"],
                *(z[key] for key in columns[1:]),
            ]
            for z in groups
        ]
        result = ratios(rows, columns, SEED, draws)
        gates = {
            k: v["ci95"][0] > (0.5 if k == name else 0)
            for k, v in result["estimates"].items()
        }
        return dict(supported=all(gates.values()), gates=gates, **result)

    return dict(paired=test("decoded", BOTH, 1), native=test("binary", ("turn",), 2))


def transfer_change(left, right, draws=20000):
    rows = [
        [32, 2 * (u["hits"] - lft["hits"]), u["binary"] - lft["binary"]]
        for lft, u in zip(left, right, strict=True)
    ]
    return ratios(rows, ["decoded", "binary"], SEED, draws)


def conditional(table, weights):
    for extra in a.SUFFIXES:
        active = {i for i in range(a.N) if any(weights[i, "map" + extra])}
        for name in a.OPERATIONS:
            vals = [
                v
                for (u, _, arm, _, _, method), v in table.items()
                if u in active and arm == "map" and method == name + extra
            ]
            yield dict(
                method=name + extra,
                groups=len(active),
                pairs=len(vals),
                **{
                    k: sum(z[k] for z in vals)
                    for k in ("hit", "tie", "binary", "both", "leader", "both_top")
                },
            )


def mirrored(table):
    # The observer knows which relative flips have been applied. No absolute polarity is supplied.
    for name in METHODS:
        for changes in ("m", "o", "both"):
            correct = tied = 0
            scale = 4 if changes == "both" else 2
            for i, f in itertools.product(range(a.N), range(a.FRAMES)):
                for m, o in r.CELLS:

                    def g(x, y):
                        return table[i, f, "map", x, y, name]["g"]

                    delta = g(m, o)
                    if changes != "o":
                        delta -= g(-m, o)
                    if changes != "m":
                        delta -= g(m, -o)
                    if changes == "both":
                        delta += g(-m, -o)
                    val = delta / scale
                    correct += int(val * m * o > 1e-7)
                    tied += int(abs(val) <= 1e-7)
            require(correct % scale == tied % scale == 0, "grouped comparisons")
            yield dict(
                method=name,
                flip=changes,
                inputs=scale * 2,
                sets=a.TOTAL // 2 // scale,
                hits=correct // scale,
                ties=tied // scale,
            )


def write(file, rows):
    data = list(rows)
    with file.open("x", encoding="ascii", newline="") as fp:
        w = csv.DictWriter(fp, list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def score(loc, bits, out, plan, weights, draws=20000):
    meta = json.loads((loc / "run.json").read_bytes())
    for name in a.FILES:
        require(read06.digest(loc, name) == meta["sha256"][name], "raw hash")
    require(
        (meta["marker"] == "U") == ("markers" in plan)
        and meta["panel_sha256"] == (a.SWAP_PLAN if "markers" in plan else a.PLAN),
        "wrong marker",
    )
    verify_actions(loc, weights)
    table = join(loc, bits, plan)
    groups = list(results_by_group(table))
    upper = list(results_by_group(table, "_U"))
    result = dict(
        L=decide(groups, draws),
        U=decide(upper, draws),
        change=transfer_change(groups, upper, draws),
    )
    result["predictions_sha256"] = p.base.digest(bits)
    write(out / "groups.csv", groups + upper)
    write(out / "active.csv", conditional(table, weights))
    write(out / "paired.csv", itertools.chain(compare(table), compare(table, "_U")))
    write(out / "summary.csv", summarize(table))
    write(out / "mirrors.csv", mirrored(table))
    with (out / "decision.json").open("xb") as fp:
        fp.write(r.d.encode(result))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("raw", "bits", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--swap", action="store_true")
    args = cli.parse_args()
    print(score(args.raw, args.bits, args.out, a.manifest(args.swap), a.read_a()))
