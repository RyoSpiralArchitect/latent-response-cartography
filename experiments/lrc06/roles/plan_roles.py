"""Cross the two observed token inventories independently in three roles."""

import hashlib
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import panel06 as h
from panel06 import d as d, p, require as require

PARENT = "f3244b43743046476bb82dca4a3d356369fe6628"
N = 96
OFFSET = 62000
SEED = 206066000
PLAN = "2a54351f3b520863fe9be0767b806b37b1d1feaf7d0825464393bbec99b8e143"
INPUTS = "17b523e71a0a9464cbb8b0019db7805c9a2d38f3f126e4b766a09f1343f22ab0"
CODES = tuple("".join(bits) for bits in itertools.product("LU", repeat=3))
ENDPOINTS = ("LLL", "UUU")
TRIALS = tuple((code, "map") for code in CODES) + tuple(
    (code, "split") for code in ENDPOINTS
)
GROUPS = tuple((code, arm, axis) for code, arm in TRIALS for axis in p.AXES)
SIGNS = tuple(itertools.product(p.SIGNS, repeat=2))
READS = N * 8 * len(GROUPS) * 4 * 4
HEADER = ("plane", "frame", "code", "arm", "axis", "m", "o", "point", "lo", "top")
DIRECT = {(0, 0): 0, (0, 4): 1, (N - 1, 3): 2, (N - 1, 7): 3}


def generate(tokenizer):
    lower = h.pool(tokenizer)[:3072]
    upper = p.ordered(p.candidates(tokenizer), "06d/caps")[:3072]
    return dict(seed=SEED, lower=lower, upper=upper)


def make(plan):
    return h.make(plan["lower"], N, OFFSET, SEED), dict(
        zip(plan["lower"], plan["upper"], strict=True)
    )


def switch(fr, table, code):
    xy, mark, bg = code
    names = [
        table[key] if z == "U" else key
        for key, z in zip(fr["names"], [xy, xy, mark], strict=True)
    ]
    return dict(
        fr,
        names=names,
        tokens=[table[key] for key in fr["tokens"]] if bg == "U" else fr["tokens"][:],
    )


def check(plan):
    lower, upper = plan["lower"], plan["upper"]
    require(
        plan["seed"] == SEED
        and len(lower) == len(upper) == 3072
        and len(set(lower + upper)) == 6144
        and all(2 <= j <= 50276 for j in upper + lower),
        "inventory",
    )
    require(lower == h.manifest()["inventory"][:3072], "source inventory")
    base, convert = make(plan)
    h.check_frames(base, N, OFFSET, SEED, h.used05())
    digest = hashlib.sha256()
    for idx, fr in enumerate(base["frames"]):
        for code in CODES:
            changed = switch(fr, convert, code)
            x, y, m = fr["names"]
            for key, other in zip(
                fr["names"] + fr["tokens"],
                changed["names"] + changed["tokens"],
                strict=True,
            ):
                role = 0 if key in (x, y) else 1 if key == m else 2
                require(
                    other == (key if code[role] == "L" else convert[key]),
                    "role assignment",
                )
        groups = []
        for code, arm, axis in GROUPS:
            item = switch(fr, convert, code)
            groups.append(
                (
                    [p.templates(item, axis, arm, m, o) for m, o in SIGNS],
                    [p.suffix(item, 1, j) for j in range(4)],
                )
            )
        digest.update(p.serialize([idx, groups]))
    return digest.hexdigest()


def manifest():
    file = HERE / "inventory.json"
    require(p.base.digest(file) == PLAN, "file hash")
    plan = json.loads(file.read_bytes())
    require(check(plan) == INPUTS, "input hash")
    return plan


def keys(i, f):
    return (
        (i, f, *group, *signs, j)
        for group, signs, j in itertools.product(GROUPS, SIGNS, range(4))
    )


if __name__ == "__main__":
    obj = generate(Path(sys.argv[1]))
    print("templates", check(obj), READS)
    loc = Path(sys.argv[2])
    with loc.open("xb") as fp:
        fp.write(p.serialize(obj))
    print("inventory", p.base.digest(loc))
