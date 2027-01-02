"""Descriptive checks separate from the five decision intervals."""

import csv
import gzip
import itertools
import math
from collections import Counter

import audit_maps09 as a
import audit_fits09 as fits
from audit_fits09 import avg, check, dot, center
from plan09 import need
import select09 as sel


def quantile(sorted_values, q):
    u = q * (len(sorted_values) - 1)
    i = int(u)
    return sorted_values[i] + (u - i) * (sorted_values[math.ceil(u)] - sorted_values[i])


def zero(x):
    m = avg(x)
    return [v - m for v in x]


def bias(data):
    lean = []
    words = []
    design = []
    target = []
    for (x, y), dist in zip(data.half, data.close):
        lean.append(avg(x) * avg(y))
        words.append([zero(x), zero(y)])
        ab = [[i - k, j - last] for (i, j), (k, last) in dist]
        design.extend(fits.centered(ab))
        target.extend(0.5 * (u + v) for u, v in zip(*words[-1]))
    cols = list(zip(*design))
    coef = fits.solve(
        [[dot(x, y) for y in cols] for x in cols], [dot(x, target) for x in cols]
    )
    n = len(words[0][0])
    word = avg([dot(x, y) / n for x, y in words])
    estimates = iter(dot(row, coef) for row in design)
    covariance = [
        sum((u - f) * (v - f) for u, v, f in zip(x, y, itertools.islice(estimates, n)))
        / (n - 1)
        for x, y in words
    ]
    slope = dot(zero(lean), zero(covariance)) / dot(zero(lean), zero(lean))
    return dict(
        word=word,
        lean=avg(lean),
        ratio=avg(lean) / word,
        spread=math.sqrt(max(slope, 0)),
        coef=coef,
    )


def matched(i, j, d, agreement, usual, mode=0):
    options = []
    for p, q in ((i, j), (j, i)):
        controls = sel.controls(p, q, d.cos, d.tops[mode], d.begins[mode])
        other = [agreement[p][k] - usual[p][k] for cost, k in controls]
        if other:
            options.append(avg(other))
    return len(options), agreement[i][j] - usual[i][j] - (
        avg(options) if options else 0.0
    )


def other_pairs(d, agreement, usual, lock, bos_map):
    top = d.tops[0]
    these = [
        matched(i, j, d, agreement, usual)
        for i, j in itertools.combinations(range(len(top)), 2)
        if top[i] == top[j] and not (i % 4 == 0 and j == i + 1)
    ]
    both = [v for n, v in these if n == 2]
    all_ = [v for n, v in these if n]
    extra = dict(
        n=len(all_),
        none=len(these) - len(all_),
        one_end=len(all_) - len(both),
        delta=avg(all_) if all_ else None,
        both_delta=avg(both) if both else None,
    )
    pairs = [matched(i, j, d, agreement, bos_map, 1) for i, j, u, v in lock["groups"]]
    need(all(n == 2 for n, _ in pairs), "BOS controls")
    bos = dict(
        n=len(pairs),
        skipped=lock["skipped"],
        delta=avg([v for _, v in pairs]) if pairs else None,
        unchanged=sum(i == j for i, j in zip(*d.tops)),
    )
    return extra, bos


def changes(rows):
    v = sorted(row[3] for row in rows)
    return dict(
        n=len(v),
        quartiles=[quantile(v, q) for q in (0.25, 0.5, 0.75)],
        leaders=sum(r[4] for r in rows),
        binary=sum(r[5] for r in rows),
    )


def details(d, c, x, values, first, lock):
    direct = []
    removed = []
    for i, z in enumerate(first["nearer"]):
        direct.append(
            [
                50.0 + 25.0 * a.sign(t) * (u + v)
                for u, v, t in zip(x[2 * i], x[2 * i + 1], z)
            ]
        )
        axis = zero(z)
        for row in values[2 * i : 2 * i + 2]:
            coef = dot(axis, row) / dot(axis, axis)
            removed.append(center([v - coef * w for v, w in zip(row, axis)]))
    residual = a.sides(removed)
    best = lock["pick"]["best"]
    m = first["weights"][best]
    tell, repeat = a.votes(m, residual), a.same(residual)
    less = dict(
        T=a.mean(tell),
        O=a.mean(repeat),
        S=a.mean(a.fraction(tell, repeat)) if a.mean(repeat) != 50.0 else None,
    )
    curve = {}
    for n in (48, 96, 192):
        if n == 192:
            w = m
        else:
            w = a.draw(d, first["sides"][: 2 * n], lock["shorter"][str(n)])[0][best]
        curve[str(n)] = a.mean(a.votes(w, x))
    y = a.sides([center(row) for pair in c.half for row in pair])
    raw = dict(
        T=a.mean(a.votes(first["raw_weights"][lock["raw"]["best"]], y)),
        O=a.mean(a.same(y)),
        delta=a.mean(a.contrast(y, d, first["raw_expected"])),
    )
    full = d.cos[0]
    edge = quantile(
        sorted(full[i][j] for i, j in itertools.combinations(range(len(d.ids)), 2)), 0.9
    )
    top = Counter(str(d.tops[0][i]) for i, j in lock["far"])
    pairs = dict(
        near_outside=sum(full[i][j] < edge for i, j in lock["near"]),
        cutoff=edge,
        far_tokens=len(top),
        far_counts=dict(top),
    )
    extra, bos = other_pairs(
        d, a.agreement(x), first["expected"], lock["bos"], first["bos"]
    )
    words = set(d.ids)
    output = dict(
        all=changes(c.output),
        words=changes([v for v in c.output if v[2] in words]),
        keys=changes([v for v in c.output if v[2] not in words]),
    )
    return dict(
        key_only=a.rate(direct),
        removed=less,
        raw=raw,
        curve=curve,
        pairs=pairs,
        remaining=extra,
        bos=bos,
        output=output,
        lean=bias(c),
    )


def tables(folder, d, x, first, lock):
    before, after = a.agreement(first["sides"]), a.agreement(x)
    pairs = [(kind, i, j) for kind in ("near", "far") for i, j in lock[kind]]
    with (folder / "ends.csv").open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        need(
            next(rows)
            == "kind i j word_i word_j top_i top_j find confirm cosine js".split(),
            "ends columns",
        )
        for (kind, i, j), row in zip(pairs, rows, strict=True):
            need(
                row[:7]
                == [
                    kind,
                    str(i),
                    str(j),
                    d.words[i],
                    d.words[j],
                    d.labels[0][i],
                    d.labels[0][j],
                ],
                "end labels",
            )
            check(
                list(map(float, row[7:])),
                [before[i][j], after[i][j], d.cos[0][i][j], d.js[0][i][j]],
            )
    # Rank by the archived weights, already checked against a reconstruction. Preserve exact ties.
    with gzip.open(folder.parent / "find/map.csv.gz", "rt") as f:
        k = lock["pick"]["best"]
        data = [
            (float(row[2 + k]), int(row[0]), int(row[1]))
            for row in list(csv.reader(f))[1:]
        ]
    data.sort(key=lambda t: -t[0])
    size, extra = divmod(len(data), 20)
    start = 0
    with (folder / "bins.csv").open() as f:
        rows = csv.reader(f)
        need(
            next(rows)
            == "bin min_weight max_weight n agree same_n same_agree other_n other_agree".split(),
            "bins columns",
        )
        for i, row in zip(range(20), rows, strict=True):
            chunk = data[start : start + size + (i < extra)]
            start += len(chunk)
            same = [after[a][b] for w, a, b in chunk if d.tops[0][a] == d.tops[0][b]]
            other = [after[a][b] for w, a, b in chunk if d.tops[0][a] != d.tops[0][b]]
            check(
                [float(t) if t else "" for t in row],
                [
                    float(i + 1),
                    chunk[-1][0],
                    chunk[0][0],
                    float(len(chunk)),
                    avg(same + other),
                    float(len(same)),
                    avg(same) if same else "",
                    float(len(other)),
                    avg(other) if other else "",
                ],
            )
    need(start == len(data), "bin coverage")
