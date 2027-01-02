"""Join the archived tables by ID. Confirmation never changes the vocabulary or the key assignments."""

import itertools
from types import SimpleNamespace
import plan09 as p
import rows09 as io
import select09 as sel


def dictionary(r, ids):
    folder = io.data("solo")
    names, solo = io.solo_table(folder, r)
    eligible, _ = sel.eligibility(solo[0])
    pos, views = sel.matrices(folder, eligible)
    cos = [[[m[pos[i]][pos[j]] for j in ids] for i in ids] for m in views]
    js = [[[0.0] * len(ids) for _ in ids] for _ in range(2)]
    index = {w: i for i, w in enumerate(ids)}
    for (a, b), d in io.checked(folder, io.ALL, itertools.combinations(sorted(ids), 2)):
        i, j = index[a], index[b]
        for m, v in zip(js, d, strict=True):
            m[i][j] = m[j][i] = io.js(v)
    xyz = [
        io.real(row)
        for _, row in io.checked(folder, io.XYZ, ((w,) for w in ids + r["keys"]))
    ]
    n = len(ids)
    return SimpleNamespace(
        ids=ids,
        words=[names[w][1:] for w in ids],
        tops=[[one[i][0] for i in ids] for one in solo],
        labels=[[one[i][1] for i in ids] for one in solo],
        begins=[[one[i][1].startswith("Ġ") for i in ids] for one in solo],
        cos=cos,
        js=js,
        places=xyz[:n],
        keys=[xyz[n + i : n + i + 2] for i in range(0, len(r["keys"]), 2)],
    )


def stage(r, s, ids):
    """The two answers have fixed identities within a context. Read the sign from the actual demonstration."""
    n = len(ids)
    frames = p.panel(r, s)
    groups = iter(io.responses(io.data(s), r, s, ids))
    half, own, output = [], [], []
    for left, right in zip(frames[::2], frames[1::2], strict=True):
        pair = []
        for fr in (left, right):
            d = []
            for w in ids + fr["keys"]:
                key, row = next(groups)
                p.need(key == (fr["k"], fr["c"], w), "question order")
                a, x, b, y, dist = row
                d.append((a - b) / 2 if p.first_is_x(fr) else (b - a) / 2)
                output.append(
                    (
                        fr["k"],
                        fr["c"],
                        w,
                        dist,
                        x != y,
                        (a > 0) - (a < 0) != (b > 0) - (b < 0),
                    )
                )
            pair.append(d)
        half.append([v[:n] for v in pair])
        own.append([v[n:] for v in pair])
    p.need(next(groups, None) is None, "extra responses")
    start = p.STAGES.index(s) * p.N
    close = []
    stage_keys = set(r["keys"][2 * start : 2 * (start + p.N)])
    for (k, i), row in io.checked(
        io.data("solo"), io.KEYS, itertools.product(r["keys"], ids)
    ):
        if k in stage_keys:
            close.append(io.real(row))
    by_key = [close[j : j + n] for j in range(0, len(close), n)]
    pairs = [
        [list(pair) for pair in zip(a, b, strict=True)]
        for a, b in zip(by_key[::2], by_key[1::2], strict=True)
    ]
    p.need(len(pairs) == p.N, "key coverage")
    return SimpleNamespace(half=half, own=own, output=output, close=pairs)
