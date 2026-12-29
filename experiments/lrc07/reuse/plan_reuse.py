"""An unchanged bank-A estimate, two matched presentation formats and three query types."""

import csv
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for loc in (HERE.parent, HERE.parent / "words"):
    sys.path.insert(0, str(loc))
import plan07 as a
from plan07 import p, r, require as require
import plan_words as w
import select_words as read
import read06

PARENT = "1355fac740e5209692bbe1b6649fbed830a77774"
PROTOCOL = "1edbc83f840e3f3a1737663903c9f88b16360b00"
SOURCE = a.OLD / "transfer/data/new"
ESTIMATES = "36339888619dbca6896736b50522f3edcf2a3d86eec2881c0a5609679a4e42c5"
TRUTH = "cb4abde0bff38f096cf4bf93cd63cacad5ca5bfcbca3da6eec79129e9ac8c720"
GEOMETRY = "0f597365b93dd155ce90c74b8795fbbcdeba7996fe5f126f8fffa66374634f02"
POOL = HERE.parent / "projection/prepared/pool.json"
POOL_HASH = "db7ffdc6c0dcf31eae185050897226580958aac18d6e363b9e4765cd745b9bc5"
SEED = 207075000
OFFSET = 10000
FRAMES = range(4)
GROUPS = range(96)
STYLES = ("short", "padded")
MODES = ("wide", "small", "word")
METHODS = ("read", "turn", "next", "broken", "strongest", "truth")
CELLS = tuple(itertools.product(STYLES, r.ARMS, p.SIGNS, p.SIGNS))
MODES_BY_METHOD = tuple(itertools.product(MODES, METHODS))
POINTS = 2 * len(MODES_BY_METHOD)
COUNT = len(GROUPS) * len(FRAMES) * len(CELLS)
PROMPTS = COUNT * POINTS
PREP = ("actions.csv", "projection.csv", "chosen.csv")
RAW = ("output.csv", "labels.csv")
ACTS = ("plane", "method", "j", "coefficient")
SCORES = ("plane", "method", "token", "dot")
CHOSEN = ("plane", "method", "plus", "minus")
LABELS = ("trial", "plane", "frame", "style", "arm", "m", "o", "polarity", "X", "Y")
P_ROWS = dict(zip(PREP, [96 * 6 * 8, 96 * 6 * 587, 96 * 6], strict=True))
ROWS = {"labels.csv": COUNT, "output.csv": COUNT * len(MODES_BY_METHOD)}
PREPARED = HERE / "prepared"
DATA = HERE / "data"
TEMPLATES = "4c5078d882b0c8b54af0ea714eb68459014347a6bb778318ac805a79e9a5dd34"


def coefficients():
    loc = SOURCE / "estimates.csv"
    require(p.base.digest(loc) == ESTIMATES, "frozen source")
    coeff = {}
    # No test-bank scores or outcomes enter any action.
    with loc.open(encoding="ascii", newline="") as fp:
        for row in csv.DictReader(fp):
            if row["bank"] != "A":
                continue
            k = int(row["plane"]), row["arm"]
            vector = coeff.setdefault(k, [])
            require(len(vector) == int(row["j"]), "basis order")
            vector.append(float(row["weight"]))
    require(sum(not any(coeff[i, "map"]) for i in GROUPS) == 19, "zero estimates")
    return coeff


def proposed(coeff, i):
    v = coeff[i, "map"]
    return dict(
        read=v,
        turn=a.perpendicular(v),
        next=coeff[(i + 1) % 96, "map"],
        broken=coeff[i, "split"],
        strongest=a.strongest(v),
    )


def privileged():
    loc = SOURCE / "targets.csv"
    require(p.base.digest(loc) == TRUTH, "reference")
    result = {}
    with loc.open(encoding="ascii", newline="") as fp:
        for row in csv.DictReader(fp):
            if row["axis"] != "d":
                continue
            point = result.setdefault(int(row["plane"]), [])
            require(len(point) == int(row["j"]), "axis order")
            point.append(float(row["weight"]))
    return result


def all_actions():
    weights = coefficients()
    acts = {i: proposed(weights, i) for i in GROUPS}
    ref = privileged()
    for i in GROUPS:
        acts[i]["truth"] = ref[i]
        require(tuple(acts[i]) == METHODS, "methods")
        for co in acts[i].values():
            require(
                len(co) == 8 and (not any(co) or abs(math.hypot(*co) - 1) < 1e-11),
                "weights",
            )
    return acts


def pool():
    require(p.base.digest(POOL) == POOL_HASH, "pool")
    ids = json.loads(POOL.read_bytes())
    require(len(ids) == 587 and sorted(set(ids)) == ids, "candidates")
    return ids


def frames():
    obj = w.manifest()
    names = p.ordered(obj["answers"], "07d/answers")
    decoys = p.ordered(obj["decoys"], "07d/decoys")
    loc = a.HERE / "frames.json"
    require(p.base.digest(loc) == a.PLAN, "L vocabulary")
    fillers = json.loads(loc.read_bytes())["inventory"]
    used = {*names, *decoys, *pool(), w.LINE, 27}
    require(len(used) == 2048 + 512 + 587 + 2 and used.isdisjoint(fillers), "roles")
    data = {}
    for i, f in itertools.product(GROUPS, FRAMES):
        off = 8 * i + f * 2
        fr = p.design(72000 + i, f, fillers, [*names[off : off + 2], 27])
        fr["tokens"][60:64] = decoys[i * 4 : i * 4 + 4]
        require(len(set(fr["tokens"])) == 68, "filler exposure")
        data[i, f] = fr
    return data


def stem(fr, style, cell):
    row = p.templates(fr, "u", *cell)
    out = []
    for j in range(0, 96, 8):
        u, v, key, gap, marker, ans, extra, _ = row[j : j + 8]
        key = key + 4 if key < 0 else key
        out.extend(
            [key, marker, ans, w.LINE]
            if style == "short"
            else [u, v, key, gap, marker, ans, extra, w.LINE]
        )
    return out


def suffix(fr, style, j):
    return [-(j + 1), 27] if style == "short" else p.suffix(fr, 1, j)


def answer(fr, style, cell):
    arm, m, o = cell
    seq = stem(fr, style, cell)
    pos, step, gap = (0, 4, 2) if style == "short" else (2, 8, 3)
    x, y = fr["names"][:2]
    true = [
        1 if seq[j + gap] == x else -1
        for j in range(pos, len(seq), step)
        if seq[j] == -1
    ]
    require(
        true == [m * o, m * o * (1 if arm == "map" else -1)]
        and seq.count(x) == seq.count(y) == 6,
        "sign",
    )
    return true[0] * (fr["split_sign"] if arm == "split" else 1)


def assignments():
    order = p.ordered(range(COUNT), "07d/trial")
    return dict(zip(order, itertools.product(GROUPS, FRAMES, CELLS), strict=True))


def templates(panel):
    h = hashlib.sha256()
    for trial, (i, f, (style, *rest)) in assignments().items():
        fr = panel[i, f]
        seq = stem(fr, style, rest)
        require(
            len(seq) == (48 if style == "short" else 96)
            and all(seq.count(k) == 2 for k in (-1, -2, -3, -4))
            and seq.count(27) == seq.count(w.LINE) == 12,
            "stem",
        )
        if style == "padded":
            reduced = [seq[j + k] for j in range(0, 96, 8) for k in (2, 4, 5, 7)]
            require(reduced == stem(fr, "short", rest), "same examples")
        tails = [suffix(fr, style, j) for j in range(POINTS)]
        require(all(len(s) == (2 if style == "short" else 6) for s in tails), "tail")
        sign = answer(fr, style, rest)
        h.update(p.serialize([trial, i, f, style, *rest, seq, tails, sign]))
    return h.hexdigest()


def manifest():
    panel = frames()
    require(templates(panel) == TEMPLATES, "fixed templates")
    return panel


def extrema(data):
    require(all(abs(d) <= 1 + 1e-11 for _, d in data), "projection range")
    return tuple(
        min(data, key=lambda item: (-sign * item[1], item[0]))[0] for sign in p.SIGNS
    )


def replay(prepared=PREPARED):
    """Check all scores and ties while replaying the committed ordered query words."""
    meta = json.loads((prepared / "run.json").read_bytes())
    for name in PREP:
        require(
            read06.digest(prepared, name) == meta["sha256"][name], "prepared digest"
        )
    acts = all_actions()
    ids = pool()
    weights = read.reading(prepared, "actions", ACTS)
    values = read.reading(prepared, "projection", SCORES)
    chosen = read.reading(prepared, "chosen", CHOSEN)
    words = {}
    for i, method in itertools.product(GROUPS, METHODS):
        v = acts[i][method]
        for j, c in enumerate(v):
            row = next(weights)
            require(
                row[:3] == [str(i), method, str(j)] and float(row[3]) == c,
                "coefficient",
            )
        scores = []
        for idx in ids:
            row = next(values)
            require(row[:3] == [str(i), method, str(idx)], "query candidate")
            scores.append((idx, float(row[3])))
        pair = extrema(scores)
        require(next(chosen) == list(map(str, [i, method, *pair])), "extrema order")
        if any(v):
            require(pair[0] != pair[1], "no range")
        else:
            require(
                pair == (ids[0], ids[0]) and all(val == 0 for _, val in scores),
                "zero fallback",
            )
        words[i, method] = pair
    require(
        all(next(source, None) is None for source in (weights, values, chosen)),
        "extra records",
    )
    return acts, words


if __name__ == "__main__":
    print(templates(frames()), COUNT, PROMPTS)
