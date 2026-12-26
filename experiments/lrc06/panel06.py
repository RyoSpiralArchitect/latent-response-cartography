"""LRC-06b held-out demonstration lists. Standard library except --generate."""

import argparse
import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design06 as d
from design06 import HERE, p, require

PILOT_COMMIT = "f543dd87eebc604f55d59f673d7a827f1b9cc834"
PILOT_SHA = "7832319ac6cf48223cb37e249b98fefc46384cb43d5a57b6992bb92a0c609c50"
STEPS = (0, 2, 5)
PLAN = "6c4ae20dcad66e3d6a9f2dcac92aa06b84caaef434ab1e991aa269641ad6f993"
INPUTS = "adf64628002d8f8d701f7b45c5fa480f2f0d0c4ec77cdbba03ee4e49429b99d1"
OFFSET = 60000
NCAND = 4096
QUERIES = tuple(itertools.product(p.GAPS, STEPS, range(4)))
HEADER = (
    "plane",
    "frame",
    "axis",
    "arm",
    "m",
    "o",
    "q",
    "k",
    "point",
    "lo",
    "top",
    "margin",
    "js_u",
    "js_w",
)
READS = d.N * p.FRAMES * len(p.LISTS) * len(QUERIES)
DIRECT = {(0, 0): 0, (0, 4): 1, (d.N - 1, 3): 2, (d.N - 1, 7): 3}


def check_selection():
    loc = HERE / "pilot"
    file = loc / "selection.json"
    rec = d.selection(loc / "solo.csv")
    require(
        file.read_bytes() == d.encode(rec)
        and p.base.digest(file) == PILOT_SHA
        and rec["adequate"]
        and rec["k"] == STEPS[1]
        and STEPS[2] == rec["k"] + 3,
        "distance drift",
    )


def pool(tokenizer):
    from tokenizers import Tokenizer

    require(p.base.digest(tokenizer) == p.base.TOKENIZER, "tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    used = p.excluded() | set(p.candidates(tokenizer))
    return p.ordered(
        [
            i
            for i in range(2, 50277)
            if i not in used
            and re.fullmatch("[a-z]{3,18}", tok.decode([i]))
            and tok.encode(tok.decode([i])).ids == [i]
        ],
        "lrc06/lower",
    )


def generate(tokenizer):
    vocab = pool(tokenizer)
    return make(vocab[:NCAND], d.N, OFFSET, d.SEED)


def make(ids, n, offset, seed):
    need = 3 * n * p.FRAMES
    require(
        len(ids) >= need + 2 * 68 and len(set(ids)) == len(ids),
        "insufficient vocabulary",
    )
    frames = []
    for i, f in itertools.product(range(n), range(p.FRAMES)):
        start = 3 * (i * p.FRAMES + f)
        frames.append(
            p.design(offset + i, f, ids[need + f // 4 :: 2], ids[start : start + 3])
        )
    return dict(seed=seed, offset=offset, inventory=ids, frames=frames)


def used05():
    old = p.excluded()
    for fr in p.manifest()["frames"]:
        old.update(fr["names"] + fr["tokens"])
    return old


def prior_ids():
    return used05() | set(manifest()["inventory"])


def check_frames(obj, n, offset, seed, previous):
    vocab = obj["inventory"]
    require(
        obj == make(vocab, n, offset, seed)
        and all(2 <= i <= 50276 for i in vocab)
        and previous.isdisjoint(vocab),
        "prior ID or panel",
    )
    names = set()
    sides = [set(), set()]
    for i in range(n):
        for f in range(p.FRAMES):
            fr = p.frame(obj, i, f)
            require(
                len(set(fr["tokens"])) == 68 and not names.intersection(fr["names"]),
                "frame IDs",
            )
            names.update(fr["names"])
            sides[f // 4].update(fr["tokens"])
            for stem in (p.templates(fr, *cell) for cell in p.LISTS):
                require(
                    len(stem) == p.STEM
                    and all(stem.count(z) == 6 for z in fr["names"][:2])
                    and all(stem.count(-j) == 2 for j in range(5, 9)),
                    "exposure",
                )
            for m, o in itertools.product(p.SIGNS, repeat=2):
                require(
                    p.templates(fr, "w", "flat", m, o)
                    == p.templates(fr, "u", "flat", -m, o),
                    "flat alias",
                )
    require(
        len(names) == 3 * n * p.FRAMES
        and not sides[0] & sides[1]
        and not names & set.union(*sides),
        "bank overlap",
    )


def suffix(fr, q, k, j):
    # Indices 0..3, 4..7, 8..11 in the query-only point table.
    return p.suffix(fr, q, 4 * STEPS.index(k) + j)


def check(obj):
    check_selection()
    require(len(obj["inventory"]) == NCAND, "inventory")
    check_frames(obj, d.N, OFFSET, d.SEED, used05())
    h = hashlib.sha256()
    for j, fr in enumerate(obj["frames"]):
        stems = [p.templates(fr, *cell) for cell in p.LISTS]
        ends = [suffix(fr, *query) for query in QUERIES]
        require(
            len(set(map(tuple, stems))) == 20 and len(set(map(tuple, ends))) == 24,
            "duplicate",
        )
        h.update(p.serialize([j, stems, ends]))
    return h.hexdigest()


def manifest():
    file = HERE / "frames.json"
    require(p.base.digest(file) == PLAN, "panel hash")
    obj = json.loads(file.read_bytes())
    require(check(obj) == INPUTS, "input hash")
    return obj


def keys(i, f):
    for cell in p.LISTS:
        for query in QUERIES:
            yield i, f, *cell, *query


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    plan = generate(args.tokenizer)
    print("reads", READS, "templates", check(plan))
    with args.out.open("xb") as fp:
        fp.write(p.serialize(plan))
    print("plan", p.base.digest(args.out))
