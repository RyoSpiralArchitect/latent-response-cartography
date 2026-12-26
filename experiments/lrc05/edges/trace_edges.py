"""Audit map contrasts from the answer attached to the positive cue. Track the same edges."""

import argparse
import csv
import gzip
import itertools
import math
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import read_edges as ec
import plan05 as plan
from plan05 import require

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "data"
FILES = {"contrasts.csv", "summary.csv", "overlap.csv"}


def rows(folder, name):
    with (folder / (name + ".csv")).open(newline="") as fp:
        return list(csv.DictReader(fp))


def independent(src):
    # Compute responses point-first and by physical direction. Use only map.
    layout = plan.manifest()
    scores = {}
    for bank in ("A", "B"):
        with gzip.open(
            src / ("panel_" + bank + ".csv.gz"), "rt", encoding="ascii", newline=""
        ) as fp:
            for i, group in itertools.groupby(
                csv.DictReader(fp), key=lambda r: int(r["plane"])
            ):
                signs = {}
                acc = defaultdict(list)
                for r in group:
                    v = int(r["point"])
                    if v >= 4 or r["arm"] != "map":
                        continue
                    a = r["axis"]
                    f, m, o = (int(r[k]) for k in ("frame", "m", "o"))
                    key = f, a, m, o
                    if key not in signs:
                        fr = plan.frame(layout, i, f)
                        ids = plan.templates(fr, a, "map", m, o)
                        positive = -5 if a == "u" else -6
                        answers = [
                            ids[j + 3] for j, t in enumerate(ids) if t == positive
                        ]
                        require(
                            len(answers) == 2 and len(set(answers)) == 1, "positive cue"
                        )
                        signs[key] = 1 if answers[0] == fr["names"][0] else -1
                    for edge, mode in itertools.product(("u", "w"), ec.CONDITIONS):
                        field = "lo" if mode == "clean" else f"{edge}_{mode}_lo"
                        acc[int(r["gap"]), v, a, edge, mode].append(
                            signs[key] * float(r[field])
                        )
                require(len(signs) == 32 and len(acc) == 256, "slot coverage")
                for k, values in acc.items():
                    require(len(values) == 16, "4 x 4 letters")
                    scores[i, bank, *k] = math.fsum(values) / 16
    require(len(scores) == 96 * 2 * 256, "response coverage")
    return scores


def paired(src, records):
    points = independent(src)
    edges = defaultdict(dict)
    for r in records:
        if r["arm"] != "map":
            continue
        i, q, p, n = (int(r[k]) for k in ("plane", "q", "positive", "negative"))
        bank, e, swap = r["bank"], r["edge"], r["mode"]
        require((e, p, n) in ec.EDGES, "unknown edge")
        reading = {}
        for a in ("u", "w"):
            x, y = [points[i, bank, q, v, a, e, swap] for v in (p, n)]
            reading[a] = (x - y) / 2
            ec.closer(reading[a], float(r["G1" if e == a else "G2"]))
        # Choose the stronger example set without the edge label.
        choice = max(reading, key=lambda axis: abs(reading[axis]))
        if abs(reading["u"]) == abs(reading["w"]):
            choice = None
        raw = float(r["unsigned1"]) > float(r["unsigned2"])
        cell = edges[q, swap]
        key = (i, p, n)
        if key not in cell:
            cell[key] = {}
        require(bank not in cell[key], "duplicate read")
        cell[key][bank] = (choice == e, reading[e], raw)
    return edges


def trace(old, new):
    require(len(old) == len(new) == 384 and old.keys() == new.keys(), "paired edges")

    def selected(data, j=0):
        return {k for k, t in data.items() if all(t[b][j] for b in ("A", "B"))}

    def signs(data, k):
        return tuple(data[k][b][1] for b in ("A", "B"))

    was = selected(old)
    now = selected(new)
    common = was & now
    npos = 0
    nneg = 0
    for k in common:
        a, b = signs(old, k), signs(new, k)
        npos += int(min(a) > 0 and min(b) > 0)
        nneg += int(min(a) > 0 and max(b) < 0)
    pairs = [(old[k][b][1], new[k][b][1]) for k in sorted(old) for b in ("A", "B")]
    counts = Counter(k[0] for k in now)
    raw = selected(new, 2)
    return dict(
        edges=len(old),
        clean=len(was),
        both=len(now),
        common=len(common),
        lost=len(was - now),
        added=len(now - was),
        pos_to_pos=npos,
        pos_to_neg=nneg,
        unsigned_both=len(raw),
        unsigned_overlap=len(now & raw),
        **{
            "planes_" + str(k): sum(counts[i] == k for i in range(96)) for k in range(5)
        },
        directed=len(pairs),
        reversed=sum(x * y < 0 for x, y in pairs),
        median_abs_clean=median(abs(x) for x, y in pairs),
        median_abs_new=median(abs(y) for x, y in pairs),
        median_abs_sum=median(abs(x + y) for x, y in pairs),
    )


def run(src, folder):
    edge = paired(src, rows(folder, "contrasts"))
    results = []
    for r in rows(folder, "summary"):
        if r["arm"] != "map" or r["observer"] != "signed":
            continue
        q = int(r["q"])
        mode = r["mode"]
        x = trace(edge[q, "clean"], edge[q, mode])
        require(x["both"] == int(r["both"]), "choice mismatch")
        for b in ("A", "B"):
            require(
                sum(t[b][0] for t in edge[q, mode].values()) == int(r[b]),
                "bank mismatch",
            )
        results.append(dict(q=q, mode=mode, **x))
    require(len(results) == 16, "mode coverage")
    ec.analyze05.table(folder / "overlap.csv", results)
    print(
        "Map readings reconstructed from positive cue answers. Matched all 384 edges across 8 conditions at each gap."
    )


def verify():
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "edges"
        ec.run(SRC, target)
        run(SRC, target)
        source = HERE / "data"
        for folder in (source, target):
            require(
                {f.name for f in folder.iterdir() if not f.name.startswith(".")}
                == FILES,
                "table names",
            )
        for k in FILES:
            require((source / k).read_bytes() == (target / k).read_bytes(), k)
    print("LRC-05 post hoc edge tables match byte for byte.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--out", type=Path, help="new output directory. Default is verification"
    )
    out = cli.parse_args().out
    if out is None:
        verify()
    else:
        ec.run(SRC, out)
        run(SRC, out)
