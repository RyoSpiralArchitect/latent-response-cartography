"""Cross-context voting, key-pair and quartet intervals. Lists alternate A and B in this implementation."""

import itertools
import math
from statistics import median

import select09 as sel
from plan09 import need
from audit_fits09 import avg, check, dot, expected


def sign(x):
    return 1.0 if x > 0 else -1.0 if x < 0 else 0.0


def sides(rows):
    return [[sign(x) for x in row] for row in rows]


def agreement(x):
    n = len(x[0])
    cross = list(zip(*x[::2]))
    other = list(zip(*x[1::2]))
    return [
        [
            50 + 25 * (dot(cross[i], other[j]) + dot(other[i], cross[j])) / len(x[::2])
            for j in range(n)
        ]
        for i in range(n)
    ]


def drawn(matrix):
    n = len(matrix)
    means = [(math.fsum(row) - row[i]) / (n - 1) for i, row in enumerate(matrix)]
    return [
        [v - (means[i] + means[j]) * 0.5 if j != i else 0.0 for j, v in enumerate(row)]
        for i, row in enumerate(matrix)
    ]


def draw(d, x, beta):
    observed = agreement(x)
    fitted = expected(d, observed, beta)
    continuation = [[-math.log(max(v, 1e-9)) for v in row] for row in d.js[0]]
    return [drawn(m) for m in (observed, fitted, continuation)], fitted


def votes(m, x):
    def predict(w, row):
        return sign(round(dot(w, row) * 1e6))

    return [
        [
            50.0 + 25.0 * (u * predict(w, b) + v * predict(w, a))
            for u, v, w in zip(a, b, m, strict=True)
        ]
        for a, b in zip(x[::2], x[1::2], strict=True)
    ]


def mean(table):
    return avg([avg(row) for row in table])


def choose(d, x, pick):
    # Every second key pair, never every second context.
    groups = [[row for k, row in enumerate(x) if (k // 2) % 2 == j] for j in range(2)]
    rates = [0.0, 0.0, 0.0]
    for j in range(2):
        weights, _ = draw(d, groups[j], pick["betas"][j])
        for i, m in enumerate(weights):
            rates[i] += 0.5 * mean(votes(m, groups[1 - j]))
    best = rates.index(max(rates))
    check(pick["cv"], rates, "FIND held out")
    check(pick["best"], best, "map choice")
    return draw(d, x, pick["betas"][2])


def ends(d, weights):
    same, different = [], []
    top = d.tops[0]
    for i, k in itertools.combinations(range(len(top)), 2):
        val = round(weights[i][k] * 1e9)
        if top[i] == top[k]:
            same.append((val, i, k))
        else:
            different.append((-val, i, k))
    middle = median(d.js[0][i][k] for _, i, k in different)

    def take(choices):
        used = set()
        found = []
        for _, i, k in sorted(choices):
            if i not in used and k not in used:
                found.append([i, k])
                used.update([i, k])
                if len(found) == 40:
                    break
        return found

    return take(x for x in different if d.js[0][x[1]][x[2]] >= middle), take(same)


def interval(t):
    n, k = len(t), len(t[0])
    need(n > 1 and k > 1 and all(len(r) == k for r in t), "table size")
    v = mean(t)

    def component(rows, length):
        return (
            sum(math.fsum(x - v for x in r) ** 2 for r in rows) * length / (length - 1)
        )

    one = component(t, n)
    two = component(zip(*t), k)
    cell = math.fsum((x - v) ** 2 for r in t for x in r)
    half = 2.5758 * math.sqrt(max(one, two, one + two - cell)) / (n * k)
    return [v, v - half, v + half]


def rate(t):
    # Transposing the table leaves the two-way variance calculation unchanged.
    return interval([[avg(row[i : i + 4]) for i in range(0, len(row), 4)] for row in t])


def same(x):
    return [
        [50.0 + 50.0 * u * v for u, v in zip(a, b)] for a, b in zip(x[::2], x[1::2])
    ]


def gate(data, x):
    wins = 0
    for contexts, answers in zip(data.half, data.own, strict=True):
        for row, (first, second) in zip(contexts, answers, strict=True):
            mid = median(row)
            wins += int(first > mid) + int(second < mid)
    o = rate(same(x))
    return {
        "keys on their own side": wins,
        "keys asked": len(x) * 2,
        "told by itself": o,
        "go on": wins * 10 >= 9 * len(x) * 2 and o[1] > 55,
    }


def fraction(votes, reference):
    u, v = mean(votes), mean(reference)
    angle = math.pi / 100
    a, b = angle * (u - 50), angle * (v - 50)
    r, s = math.sin(a), math.sin(b)
    value = 100 * r * abs(r) / s
    du = math.pi * 2 * abs(r) * math.cos(a) / s
    dv = -angle * value * math.cos(b) / s
    return [
        [value + du * (x - u) + dv * (y - v) for x, y in zip(xs, ys)]
        for xs, ys in zip(votes, reference)
    ]


def held(x, i, j):
    return [50.0 + 25.0 * (a[i] * b[j] + a[j] * b[i]) for a, b in zip(x[::2], x[1::2])]


def contrast(x, d, expected_map):
    out = []
    for i in range(0, len(d.ids), 4):
        delta = [v - expected_map[i][i + 1] for v in held(x, i, i + 1)]
        for a, b in ((i, i + 1), (i + 1, i)):
            choices = [k for _, k in sel.controls(a, b, d.cos, d.tops[0], d.begins[0])]
            need(choices and i + 2 + (a - i) in choices, "missing matched control")
            for c in choices:
                for j, v in enumerate(held(x, a, c)):
                    delta[j] -= 0.5 * (v - expected_map[a][c]) / len(choices)
        out.append(delta)
    return out


def verdict(found, passes):
    if not passes:
        return dict.fromkeys(["map", "near", "far", "word"], "undecided")
    _, lo, hi = found["map"]
    first = "stays" if lo > 54 else ("not seen" if hi < 52 else "undecided")
    _, lo, hi = found["word"]
    second = (
        "mark"
        if lo > 0.5
        else "apart"
        if hi < -0.5
        else "no mark"
        if hi < 2
        else "undecided"
    )
    out = dict(map=first, word=second, near="not read", far="not read")
    if first == "stays":
        out["near"] = "found" if found["near"][1] > 51 else "not found"
        out["far"] = "found" if found["far"][2] < 50 else "not found"
    return out
