"""LRC-06c. New lists and probes for a rotated, unlabelled eight-dimensional axis."""

import hashlib
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import panel06 as h
from panel06 import d as d, p, require as require

N = 96
DIM = 8
SLOTS = range(DIM + 1)  # 8 coordinate probes plus 1 new oblique query
SEED = 206062000
TARGET = 206063000
HOLD = 206064000
OFFSET = 61000
H = 1 / 32
PLAN = "a8c65d52976a88de984264bb3cbdaf752536fe26f977cfc36b704cd090fa0f2d"
INPUTS = "abd760ceac39753f42de073d450e5150a77637fc0bba29ecfba4c33dedebae0d"
ARMS = ("map", "split")
SIGNS = (1, -1)
CELLS = tuple(itertools.product(SIGNS, repeat=2))
LISTS = tuple((arm, m, o) for arm in ARMS for m, o in CELLS)
QUERY = tuple(itertools.product(SLOTS, SIGNS))
SOLO = ("plane", "j", "top_p", "top_n", "gap_p", "gap_n", "js")
PAIRS = ("plane", "frame", "arm", "m", "o", "j", "L_p", "L_n", "top_p", "top_n")
COORDS = ("plane", "axis", "j", "weight")
FILES = ("solo.csv", "pairs.csv", "targets.csv")
SIZE = {
    "pairs.csv": N * p.FRAMES * len(LISTS) * len(SLOTS),
    "solo.csv": N * len(SLOTS),
    "targets.csv": N * 3 * DIM,
}
DIRECT = {(0, 0): 0, (0, 4): 1, (N - 1, 3): 2, (N - 1, 7): 3}


def generate(tokenizer):
    vocab = h.pool(tokenizer)[h.NCAND : h.NCAND + 2560]
    return h.make(vocab, N, OFFSET, SEED)


def check(plan):
    require(len(plan["inventory"]) == 2560, "reserved panel")
    h.check_frames(plan, N, OFFSET, SEED, h.prior_ids())
    digest = hashlib.sha256()
    for j, fr in enumerate(plan["frames"]):
        stems = [p.templates(fr, "u", *cell) for cell in LISTS]
        ends = [p.suffix(fr, 1, r) for r in range(len(QUERY))]
        require(
            len(set(map(tuple, stems))) == 8 and len(set(map(tuple, ends))) == 18,
            "layout",
        )
        digest.update(p.serialize([j, stems, ends]))
    return digest.hexdigest()


def manifest():
    loc = HERE / "frames.json"
    require(p.base.digest(loc) == PLAN, "rotation manifest")
    obj = json.loads(loc.read_bytes())
    require(check(obj) == INPUTS, "rotation templates")
    return obj


def keys(name):
    if name == "solo.csv":
        return itertools.product(range(N), SLOTS)
    if name == "targets.csv":
        return itertools.product(range(N), ("d", "e", "z"), range(DIM))
    require(name == "pairs.csv", "pairs")
    return (
        (i, f, *cell, j)
        for i, f, cell, j in itertools.product(range(N), range(p.FRAMES), LISTS, SLOTS)
    )


if __name__ == "__main__":
    obj = generate(Path(sys.argv[1]))
    print("templates", check(obj), SIZE)
    loc = Path(sys.argv[2])
    with loc.open("xb") as fp:
        fp.write(p.serialize(obj))
    print("manifest", p.base.digest(loc))
