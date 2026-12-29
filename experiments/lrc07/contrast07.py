"""Cross two source inventories with two query markers. Keep two- and eight-query tasks separate."""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score07 as s
from score07 import a, r, require, ratios

SEED = 207071000


def vote(values):
    """First column is the unknown base, then the two reversals, then both. No labels."""
    x, y, z, q = values
    require(all(math.isfinite(v) for v in values), "finite")
    return s.decode07.decode((x + q) / 2, (y + z) / 2)


def correct(table, plan, i, f, method, arm):
    def item(m, o):
        return table[i, f, arm, m, o, method]

    m, o = min(r.CELLS, key=lambda pair: item(*pair)["trial"])
    links = [(m, o), (-m, o), (m, -o), (-m, -o)]
    guess = vote([item(x, y)["g"] for x, y in links])
    return int(guess == a.answers(a.frame(plan, i, f), (arm, m, o)))


def sets(table, plan, extra):
    for i in range(a.N):
        fields = {}
        for name in ("read", *s.BOTH, "strongest", "small", "repeat"):
            method = (
                "read" + extra
                if name == "inconsistent"
                else name
                if name == "repeat"
                else name + extra
            )
            arm = "split" if name == "inconsistent" else "map"
            fields[name] = sum(
                correct(table, plan, i, f, method, arm) for f in range(4)
            )
        yield fields


def decision(records, draws=20000):
    columns = ["read", *s.BOTH]
    entries = [
        [4, row["read"], *(row["read"] - row[key] for key in s.BOTH)] for row in records
    ]
    result = ratios(entries, columns, SEED, draws)
    gates = {
        k: v["ci95"][0] > (0.5 if k == "read" else 0)
        for k, v in result["estimates"].items()
    }
    return dict(
        supported=all(gates.values()),
        gates=gates,
        counts={k: sum(z[k] for z in records) for k in records[0]},
        **result,
    )


def calculate(loc, output, draws=20000, bits=None):
    multi = {}
    single = {}
    summary = {}
    rows = []
    for marker, raw in (("L", loc / "data"), ("U", loc / "marked")):
        swap = marker == "U"
        plan = a.manifest(swap)
        pred = raw / "predictions.csv" if bits is None else bits[marker]
        table = s.join(raw, pred, plan)
        controls = {(v["method"], v["flip"]): v["hits"] for v in s.mirrored(table)}
        for src, extra in zip(("L", "U"), a.SUFFIXES, strict=True):
            z = list(sets(table, plan, extra))
            single[src, marker] = list(s.results_by_group(table, extra))
            multi[src, marker] = z
            result = decision(z, draws)
            require(
                result["counts"]["read"] == controls["read" + extra, "both"],
                "mirror check",
            )
            summary[src + marker] = result
            rows.extend(
                dict(source=src, marker=marker, plane=i, **v) for i, v in enumerate(z)
            )
    require(
        (loc / "data/actions.csv").read_bytes()
        == (loc / "marked/actions.csv").read_bytes()
        and (loc / "data/labels.csv").read_bytes()
        == (loc / "marked/labels.csv").read_bytes(),
        "matched trials",
    )
    changes = {}
    for src in ("L", "U"):
        contrasts = []
        for i in range(a.N):
            x, y = [single[src, m][i] for m in "LU"]
            u, v = [multi[src, m][i]["read"] for m in "LU"]
            contrasts.append(
                [
                    32,
                    2 * (y["hits"] - x["hits"]),
                    y["binary"] - x["binary"],
                    8 * (v - u),
                ]
            )
        changes[src] = ratios(contrasts, ["decoded", "binary", "eight"], SEED, draws)
    s.write(output / "quartets.csv", rows)
    data = dict(eight=summary, marker_change=changes)
    with (output / "contrast.json").open("xb") as fp:
        fp.write(r.d.encode(data))
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    opt = cli.parse_args()
    print(calculate(a.HERE, opt.out))
