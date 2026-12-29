"""LRC-07c. Only the query key changes. No output-driven tuning."""

import hashlib
import itertools
import json
import re
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "words"))
import plan_words as w
import select_words as sel
from plan_words import p as p, require as require, h as h

PARENT = "c2947411d493437fa3940dfd23544e47dfeb6409"
PROTOCOL = "33d607c3abda0886229b467e89e2b2c08eb02ec4"
SEED = 207074000
METHODS = ("projection", "neighbor")
CANDIDATES = 587
SCORES = ("group", "j", "candidate", "projection", "first", "second")
CHOSEN = ("group", "j", "kind", "first", "second", "score")
SIZE = len(w.TEST) * 8 * CANDIDATES
COUNT = len(w.TEST) * 4 * 8 * 16 * 2
PREP = ("pool.json", "scores.csv", "queries.csv")
RAW = tuple(k + ".csv" for k in METHODS)
CAL = w.HERE / "data/calibrate/selected.csv"
WIN = w.HERE / "data/pilot/winner.json"


def candidates(tok, obj):
    disallowed = {
        tok.decode([j]).strip().lower()
        for name in ("keys", "answers", "decoys")
        for j in obj[name]
    }
    ids = []
    for j in range(2, 50277):
        v = tok.decode([j])
        if (
            re.fullmatch("[A-Z][a-z]{2,18}", v)
            and v.lower() not in disallowed
            and tok.encode(v).ids == [j]
        ):
            ids.append(j)
    validate(ids, obj)
    return ids


def validate(ids, obj):
    require(
        len(ids) == CANDIDATES
        and ids == sorted(set(ids))
        and min(ids) >= 2
        and max(ids) <= 50276,
        "inventory",
    )
    require(
        set(ids).isdisjoint(obj["keys"] + obj["answers"] + obj["decoys"]), "overlap"
    )
    require(
        set(ids).isdisjoint(
            {w.LINE, *itertools.chain.from_iterable(w.STYLES.values())}
        ),
        "separators",
    )


def best(rows):
    """Excluding one index still leaves at least one of the two best for each endpoint."""
    out = []
    for method in METHODS:
        first = {j: (proj if method == "projection" else a) for j, proj, a, b in rows}
        second = {j: (-proj if method == "projection" else b) for j, proj, a, b in rows}

        def top(col):
            return sorted(col, key=lambda j: (-col[j], j))[:2]

        x, y = min(
            ((u, v) for u in top(first) for v in top(second) if u != v),
            key=lambda xy: (-(Fraction(first[xy[0]]) + Fraction(second[xy[1]])), *xy),
        )
        out.append((method, x, y, first[x] + second[y]))
    return out


def reconstruct(loc, obj):
    ids = json.loads((loc / "pool.json").read_bytes())
    validate(ids, obj)
    rows = sel.reading(loc, "scores", SCORES)
    chosen = sel.reading(loc, "queries", CHOSEN)
    maps = {(i, k): [] for i, k in itertools.product(w.TEST, METHODS)}
    for i, j in itertools.product(w.TEST, range(8)):
        values = []
        for idx in ids:
            row = next(rows)
            require(row[:3] == [str(i), str(j), str(idx)], "candidate order")
            scores = tuple(map(float, row[3:]))
            require(all(abs(x) <= 1 + 1e-10 for x in scores), "unit vectors")
            values.append((idx, *scores))
        for kind, x, y, v in best(values):
            recorded = next(chosen)
            require(
                recorded[:5] == list(map(str, [i, j, kind, x, y]))
                and float(recorded[5]) == v,
                "assignment",
            )
            maps[i, kind].extend([x, y])
    require(next(rows, None) is None and next(chosen, None) is None, "extras")
    return maps


def template_hash(obj, keys, style, tok=None):
    n = 0
    digest = hashlib.sha256()
    for i in w.TEST:
        plan = w.design(obj, i)
        for f, cell in itertools.product(range(4, 8), w.CELLS):
            before = w.stem(plan, f, cell, style)
            x, y = plan["frames"][f]["names"][:2]
            for kind in METHODS:
                probes = keys[i, kind]
                require(
                    len(probes) == 16 and set(probes).isdisjoint(before), "key exposure"
                )
                digest.update(
                    p.serialize(
                        [i, f, cell, before, style, kind, probes, w.STYLES[style]]
                    )
                )
                if tok is not None:
                    for key in probes:
                        for suffix in ([], [x], [y]):
                            seq = [*before, key, *w.STYLES[style], *suffix]
                            require(
                                tok.encode(tok.decode(seq)).ids == seq, "literal query"
                            )
                            n += 1
    return digest.hexdigest(), n


def winner():
    value = json.loads(WIN.read_bytes())["style"]
    require(value in w.STYLES, "delimiter")
    return value
