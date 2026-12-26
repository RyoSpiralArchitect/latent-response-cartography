"""LRC-05. Generate a two-bank set of frames without a checkpoint or model outputs."""

import argparse
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lrc04"))
import prior04
from layout04 import base, require

HERE = Path(__file__).resolve().parent
PARENT = "7052cfdf2fa4c2ddb430123389971874986dd576"
SEED = 2026122705
N = 96
FRAMES = 8
AXES = ("u", "w")
SIGNS = (1, -1)
GAPS = (1, 4)
ARMS = ("map", "split", "flat")
BANKS = ("A", "B")
# x0..x3 are the square's corners in circular order. x4..x7 are the four anchors.
CORNERS = ((1, 1), (-1, 1), (-1, -1), (1, -1))
ANCHORS = ((1, 0), (0, 1), (-1, 0), (0, -1))
POINTS = CORNERS + ANCHORS


def physical(axis, arm, m, o):
    """For the constant answers, W with sign m is exactly U with sign -m."""
    return ("u", "flat", -m, o) if (axis, arm) == ("w", "flat") else (axis, arm, m, o)


LOGICAL = tuple(itertools.product(AXES, ARMS, SIGNS, SIGNS))
LISTS = tuple(cell for cell in LOGICAL if physical(*cell) == cell)
MODES = ("pc", "random", "aligned", "rest", "full", "h2", "h7")
XTRA = tuple(itertools.product(AXES, MODES))
STEM = 96
TAIL = 6
READS = N * FRAMES * len(LISTS) * len(GAPS) * len(POINTS)
PLAN = "22688277900d2fac58697ab732fff0eb2962c36699376609c8f99e6a776e50ee"
INPUTS = "e7e4550cc10c58edfb7015bbfb484ee5870cf54b1bc2942cf2bc42f54b0e5ac9"


def ordered(items, tag):
    def key(x):
        return hashlib.sha256(f"{SEED}/{tag}/{x}".encode("ascii")).digest()

    return sorted(items, key=key)


def key(axis, s):
    return ANCHORS.index((s, 0) if axis == "u" else (0, s))


def side(i, a):
    return POINTS[i][AXES.index(a)]


def peer(i, a):
    require(i in range(4), "corner required")
    return i ^ (1 if a == "u" else 3)


def midpoint(i, a):
    # The edge from corner i to its partner across coordinate a.
    other = "w" if a == "u" else "u"
    return 4 + key(other, side(i, other))


EDGES = tuple((a, i, peer(i, a)) for a in AXES for i in range(4) if i < peer(i, a))


def excluded():
    ids = prior04.earlier()
    for f in prior04.l.manifest()["frames"]:
        for name, group in f.items():
            if name != "order":
                ids.update(group)
    return ids


def candidates(tokenizer):
    from tokenizers import Tokenizer

    require(base.digest(tokenizer) == base.TOKENIZER, "tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    used = excluded()
    return [
        i
        for i in range(2, 50277)
        if i not in used
        and re.fullmatch(" [A-Z][a-z]{2,12}", tok.decode([i]))
        and tok.encode(tok.decode([i])).ids == [i]
    ]


def shape(order, a):
    seq = [k for k in order if ANCHORS[k][a]]
    return int(seq[0] == seq[-1])


def design(i, f, words, names):
    tag = f"plane{i}/frame{f}"
    idx = f % 4
    first = ordered(range(4), tag + "/first")
    # For each axis, balance whether the first and last relevant anchors are identical.
    bits = ordered(range(4), f"{i}/{f // 4}/bits")[idx]
    endings = [
        p
        for p in itertools.permutations(range(4))
        if all(shape(first + list(p), a) == ((bits >> a) & 1) for a in (0, 1))
    ]
    order = first + list(ordered(endings, tag + "/last")[0])
    # All four possibilities for the first and last answers, independently of the mapping.
    code = ordered(range(4), f"{i}/{f // 4}/bookends")[idx]
    left, right = SIGNS[code // 2], SIGNS[code % 2]
    book = [left, -left, -right, right]
    polarity = ordered(range(4), f"{i}/{f // 4}/nuisance")
    # Vary the nominal sign of the split contrast between frames, balanced within each bank.
    orient = ordered(range(4), f"{i}/{f // 4}/split")[idx]
    return dict(
        names=names,
        order=order,
        book=book,
        polarity=SIGNS[polarity[idx] // 2],
        split_sign=SIGNS[orient // 2],
        tokens=ordered(words, tag + "/background")[:68],
    )


def generate(tokenizer):
    vocab = ordered(candidates(tokenizer), "candidates")
    need = 3 * N * FRAMES
    require(len(vocab) >= need + 2 * 68, "candidate inventory")
    pools = (vocab[need::2], vocab[need + 1 :: 2])
    frames = []
    for i, f in itertools.product(range(N), range(FRAMES)):
        start = 3 * (FRAMES * i + f)
        frames.append(design(i, f, pools[f // 4], vocab[start : start + 3]))
    return dict(seed=SEED, pool=len(vocab), frames=frames)


def frame(plan, i, f):
    return plan["frames"][i * FRAMES + f]


def templates(f, axis, arm, m, o):
    """12 slots of length 8. Negative IDs encode continuous inputs as -(index+1)."""
    x, y, mark = f["names"]
    tokens = f["tokens"]
    stem = []
    j = decoy = 0
    for pos in range(12):
        if pos in (0, 5, 6, 11):
            cue = tokens[60 + decoy]
            answer = f["book"][decoy]
            decoy += 1
        else:
            k = f["order"][j]
            half = 1 if j < 4 else -1
            j += 1
            a = "u" if k % 2 == 0 else "w"
            s = ANCHORS[k][AXES.index(a)]
            actual = s * o
            if arm == "flat":
                answer = m if a == axis else -m
            elif a == axis:
                answer = m * s
                if arm == "split":
                    actual *= half
            else:
                answer = s * half * f["polarity"]
            cue = -(5 + key(a, actual))
        p, q, spacer, r, t = tokens[5 * pos : 5 * pos + 5]
        stem.extend([p, q, cue, spacer, mark, x if answer == 1 else y, r, t])
    return stem


def suffix(f, gap, point):
    seq = f["tokens"][-4:].copy()
    seq.insert(4 - gap, -(point + 1))
    return [*seq, f["names"][2]]


def frames(plan):
    for i, f in itertools.product(range(N), range(FRAMES)):
        yield i, f, frame(plan, i, f)


def serialize(plan):
    return (json.dumps(plan, separators=(",", ":"), sort_keys=True) + "\n").encode()


def check(plan):
    require(plan["seed"] == SEED and len(plan["frames"]) == N * FRAMES, "frame count")
    h = hashlib.sha256()
    names = set()
    banks = [set(), set()]
    for i, f, fr in frames(plan):
        ns = fr["names"]
        bank = f // 4
        require(not names.intersection(ns) and len(ns) == 3, "repeated names")
        names.update(ns)
        require(
            len(fr["tokens"]) == 68 and len(set(fr["tokens"])) == 68, "frame vocabulary"
        )
        banks[bank].update(fr["tokens"])
        stems = [templates(fr, *cell) for cell in LISTS]
        require(len(set(map(tuple, stems))) == len(LISTS), "duplicate list")
        for m, o in itertools.product(SIGNS, repeat=2):
            require(
                templates(fr, "w", "flat", m, o)
                == templates(fr, *physical("w", "flat", m, o)),
                "flat alias",
            )
        for stem in stems:
            require(
                len(stem) == STEM and stem.count(ns[0]) == stem.count(ns[1]) == 6,
                "stem inventory",
            )
            require(all(stem.count(-k) == 2 for k in range(5, 9)), "anchor exposure")
        ends = [suffix(fr, q, x) for q, x in itertools.product(GAPS, range(8))]
        require(len(set(map(tuple, ends))) == 16, "duplicate query")
        h.update(serialize([i, f, stems, ends]))
    require(
        not banks[0] & banks[1] and names.isdisjoint(set.union(*banks)), "bank leakage"
    )
    require((names | banks[0] | banks[1]).isdisjoint(excluded()), "previous ID")
    return h.hexdigest()


def manifest():
    p = HERE / "frames.json"
    require(base.digest(p) == PLAN, "frame file")
    obj = json.loads(p.read_bytes())
    require(check(obj) == INPUTS, "input templates")
    return obj


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    plan = generate(args.tokenizer)
    print("available", plan["pool"], "inputs", READS, "templates", check(plan))
    with args.output.open("xb") as out:
        out.write(serialize(plan))
    print("plan", base.digest(args.output))
