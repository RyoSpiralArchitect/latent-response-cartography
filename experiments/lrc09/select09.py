"""Rebuild every quartet from archived continuations and input cosines, using only the standard library."""

import itertools
import math
import re
import sys
from array import array
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan09 as p
import rows09 as io
from plan09 import need

WIDTH = (0.02, 0.05, 0.10)


def eligibility(solo):
    letters = [i for i, (_, s, m) in solo.items() if re.fullmatch("Ġ?[A-Za-z]+", s)]
    kept = sorted(i for i in letters if solo[i][2] >= 0.10)
    return kept, dict(
        nonletters=len(solo) - len(letters),
        under_margin=len(letters) - len(kept),
        eligible=len(kept),
    )


def matrices(folder, ids):
    """Three symmetric matrices over eligible IDs. Use compact storage even before selection."""
    n = len(ids)
    pos = {w: i for i, w in enumerate(ids)}
    cos = [[array("d", [0.0]) * n for _ in ids] for _ in WIDTH]
    for m in cos:
        for i in range(n):
            m[i][i] = 1.0
    for (a, b), values in io.checked(folder, io.COS, itertools.combinations(ids, 2)):
        i, j = pos[a], pos[b]
        for m, v in zip(cos, io.real(values, 1 + 1e-12), strict=True):
            m[i][j] = m[j][i] = v
    return pos, cos


def controls(i, j, cos, top, begins):
    for k in range(len(top)):
        if top[k] == top[i] or begins[k] != begins[i] or k == i or k == j:
            continue
        d = [abs(m[i][k] - m[i][j]) / w for m, w in zip(cos, WIDTH)]
        if max(d) <= 1:
            yield sum(d), k


def choose(pairs, cos, top, begins):
    """(JS, ID-order index, ID-order index). Do not spend controls of a skipped pair."""
    taken = set()
    used = Counter()
    sets = []
    skipped = 0
    for _, a, b in sorted(pairs):
        if used[top[a]] >= 8 or a in taken or b in taken:
            continue
        group = [a, b]
        for i, j in [(a, b), (b, a)]:
            candidates = (
                (cost, k)
                for cost, k in controls(i, j, cos, top, begins)
                if k not in taken and k not in group
            )
            _, word = min(candidates, default=(None, None))
            if word is None:
                break
            group.append(word)
        if len(group) < 4:
            skipped += 1
            continue
        sets.append(group)
        taken.update(group)
        used[top[a]] += 1
        if len(sets) == 92:
            break
    return sets, skipped


def geometry(folder, r, solos):
    ids, counts = eligibility(solos[0])
    pos, cos = matrices(folder, ids)
    top = [solos[0][i][0] for i in ids]
    begins = [solos[0][i][1].startswith("Ġ") for i in ids]
    shared = (
        (a, b) for a, b in itertools.combinations(ids, 2) if top[pos[a]] == top[pos[b]]
    )
    same = {pair: io.js(v) for pair, (v,) in io.checked(folder, io.SAME, shared)}
    sets, n = choose(
        ((v, pos[a], pos[b]) for (a, b), v in same.items()), cos, top, begins
    )
    groups = [[ids[i] for i in group] for group in sets]
    need(
        p.read(folder / "selection.json") == dict(sets=groups, skipped=n),
        "quartet replay",
    )
    chosen = sum(groups, [])
    for pair, (v, w) in io.checked(
        folder, io.ALL, itertools.combinations(sorted(chosen), 2)
    ):
        io.js(w)
        d = io.js(v)
        if pair in same:
            need(abs(d - same[pair]) < 1e-12, "shared JS drift")
    norms = {}
    for (w,), row in io.checked(folder, io.XYZ, ((w,) for w in chosen + r["keys"])):
        x = io.real(row, 2.1)
        scale = math.hypot(*x)
        need(scale > 0, "zero vector")
        norms[w] = [v / scale for v in x]
    for (k, i), row in io.checked(
        folder, io.KEYS, itertools.product(r["keys"], chosen)
    ):
        _, q = io.real(row, 1 + 1e-12)
        need(
            abs(sum(a * b for a, b in zip(norms[k], norms[i])) - q) < 1e-10,
            "key cosine",
        )
    for a, b in itertools.combinations(chosen, 2):
        for m, size in zip(cos[1:], (30, 8)):
            x, y = norms[a][:size], norms[b][:size]
            here = sum(u * v for u, v in zip(x, y)) / (math.hypot(*x) * math.hypot(*y))
            need(abs(m[pos[a]][pos[b]] - here) < 1e-10, "word cosine")
    stats = dict(
        **counts,
        same_pairs=len(same),
        skipped=n,
        quartets=len(sets),
        go_on=len(sets) >= 46,
    )
    return chosen, stats


def audit(folder, r, show=False):
    io.receipt(folder, "solo", r, [])
    _, solos = io.solo_table(folder, r)
    selected, stats = geometry(folder, r, solos)
    if show:
        print(stats)
    return selected


if __name__ == "__main__":
    audit(Path(sys.argv[1]), p.inventory(), True)
