"""LRC-04 offline reconstruction. No model or third-party dependency is needed."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules04 as r
from rules04 import l, require


def lines(folder, meta):
    for k, v in {**r.expected(), "rows": l.ROWS}.items():
        require(meta[k] == v, "metadata " + k)
    require(
        datetime.fromisoformat(meta["started_utc"])
        < datetime.fromisoformat(meta["ended_utc"]),
        "timing",
    )
    plain = folder / "readouts.csv"
    compressed = folder / "readouts.csv.gz"
    require(plain.is_file() != compressed.is_file(), "exactly one readout source")
    h = hashlib.sha256()
    with plain.open("rb") if plain.is_file() else gzip.open(compressed, "rb") as f:
        for line in f:
            h.update(line)
            yield line.decode("ascii")
    require(h.hexdigest() == meta["readouts_sha256"], "readout digest")


def controls(meta, ids, direct):
    require(len(ids) == 1232 and len(direct) == 224, "expected control counts")
    for row in meta["control_checks"]:
        ident = tuple(row[:6])
        require(ident in ids, "control order or duplicate")
        ids.remove(ident)
        n = 3 if ident[2:] in l.CORNERS else 1
        require(
            len(row) == 6 + n and all(0 <= x <= r.TOL for x in row[6:]), "control error"
        )
    for row in meta["direct_checks"]:
        ident = tuple(row[:7])
        require(
            ident in direct and len(row) == 8 and 0 <= row[-1] <= r.TOL, "direct check"
        )
        direct.remove(ident)
    require(not ids and not direct, "missing controls")


def parse(raw, ident, x, y, modes):
    require(
        len(raw) == len(r.HEADER) and raw[:10] == list(map(str, ident)),
        "readout identity",
    )
    fields = {}
    for j, m in enumerate(r.MODES):
        items = raw[10 + j * 3 : 13 + j * 3]
        if m not in modes:
            require(items == ["", "", ""], "out-of-panel values")
            continue
        lo, top, js = float(items[0]), int(items[1]), float(items[2])
        require(
            math.isfinite(lo) and -1 <= top < 50304 and 0 <= js <= math.log(2) + 1e-12,
            "numeric readout",
        )
        require(
            (top != x or lo > 0) and (top != y or lo < 0), "winner and sign disagree"
        )
        require(m != r.ref(m) or js == 0, "reference JS")
        fields[m] = (lo, top, js)
    return fields


def behavior(rows, m, x, y):
    idx = [j for j in range(80) if j % 10 < 2]
    old = [rows[i][r.ref(m)] for i in idx]
    new = [rows[i][m] for i in idx]
    signs = [
        r.polarity("pq"[i // 40], l.base.CELLS[(i // 10) % 4][0])
        * (1 if i % 10 == 0 else -1)
        for i in idx
    ]
    forced = [s * v[0] > 0 for s, v in zip(signs, new, strict=True)]
    hits = [(x if s > 0 else y) == v[1] for s, v in zip(signs, new, strict=True)]

    def four(ok):
        return sum(all(ok[j * 2 + p] for p in (0, 1, 8, 9)) for j in range(4))

    aligned = list(zip(old, new, strict=True))
    return dict(
        n=len(idx),
        correct=sum(forced),
        hits=sum(hits),
        lists=4,
        four_choice=four(forced),
        four_top=four(hits),
        flipped=sum(u[0] * v[0] < 0 for u, v in aligned),
        changed=sum(u[1] != v[1] for u, v in aligned),
        unchanged=sum(u[0] * v[0] > 0 and u[1] == v[1] != -1 for u, v in aligned),
        ties=sum(v[0] == 0 or v[1] == -1 for v in new),
        JS=mean(v[2] for v in new),
    )


def read(folder):
    meta = json.loads((folder / "run.json").read_bytes())
    source = csv.reader(lines(folder, meta))
    require(tuple(next(source)) == r.HEADER, "header")
    scores = defaultdict(list)
    totals = defaultdict(list)
    expected = set()
    direct = set()
    for ident, (x, y), _ in l.batches(l.manifest()):
        k, family, *cell = ident
        modes = r.stages(cell)
        require(ident not in expected, "duplicate design")
        expected.add(ident)
        direct.update((*ident, m) for m in r.direct(k, cell))
        group = []
        for t, (mapping, o), query in l.indices():
            raw = next(source, None)
            require(raw is not None, "truncated file")
            group.append(parse(raw, (*ident, t, mapping, o, query), x, y, modes))
        j = {m: r.signed([row[m][0] for row in group]) for m in modes}
        scores[ident[1:]].append(j)
        for m in modes:
            totals[ident[1:], m].append(behavior(group, m, x, y))
    require(next(source, None) is None, "trailing data")
    controls(meta, expected, direct)
    return scores, totals


def interval(v, draws):
    require(len(v) == l.N and len(draws) == 20000, "replicates")
    bs = sorted(math.fsum(v[i] for i in d) / l.N for d in draws)
    loo = [mean(v[:i] + v[i + 1 :]) for i in range(l.N)]
    return dict(
        estimate=mean(v),
        low=bs[499],
        high=bs[19499],
        positive=sum(t > 0 for t in v),
        loo_min=min(loo),
        loo_max=max(loo),
    )


def summarize(scores, totals):
    rng = random.Random(2704)
    draws = [rng.choices(range(l.N), k=l.N) for _ in range(20000)]
    units, effects, events, grid = [], [], [], []
    decisions = {}
    for family in l.FAMILIES:
        wins = {}
        for cell in l.CELLS:
            identity = dict(zip(r.IDS[1:6], (family, *cell), strict=True))
            batches = scores[family, *cell]
            require(len(batches) == l.N, "frame count")
            modes = r.stages(cell)
            stats = defaultdict(list)
            for k, values in enumerate(batches):
                require(tuple(values) == modes, "modes")
                summary = r.estimates(values)
                for name, t in summary.items():
                    stats[name].append(t)
                for m, j in values.items():
                    units.append(
                        dict(
                            **identity,
                            frame=k,
                            mode=m,
                            J=j,
                            E=(values[r.ref(m)] - j) / 2,
                        )
                    )
            bounds = {name: interval(v, draws) for name, v in stats.items()}
            effects.extend(
                dict(**identity, metric=name, **s) for name, s in bounds.items()
            )
            wins[cell] = r.winner(bounds)
            grid.append(
                dict(
                    **identity,
                    standard=int(cell in l.GRID),
                    J=bounds["J"]["estimate"],
                    E7=bounds["E_h7"]["estimate"],
                    E2=bounds["E_h2"]["estimate"],
                    **bounds["H"],
                    winner=wins[cell] or "withheld",
                )
            )
            for m in modes:
                parts = totals[(family, *cell), m]
                require(len(parts) == l.N, "behavior coverage")
                events.append(
                    dict(
                        **identity,
                        mode=m,
                        **{
                            name: (mean if name == "JS" else sum)(
                                row[name] for row in parts
                            )
                            for name in parts[0]
                        },
                    )
                )
        decisions[family] = r.decide(wins)
    return decisions, dict(units=units, grid=grid, effects=effects, behavior=events)


def run(folder, out):
    decisions, tables = summarize(*read(folder))
    out.mkdir(parents=True, exist_ok=False)
    (out / "decision.json").write_text(
        json.dumps(decisions, indent=2, allow_nan=False) + "\n"
    )
    for name, rows in tables.items():
        with (out / (name + ".csv")).open("x", newline="") as fp:
            w = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    return decisions


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("folder", "out"):
        cli.add_argument(arg, type=Path)
    print(json.dumps(run(**vars(cli.parse_args())), indent=2))
