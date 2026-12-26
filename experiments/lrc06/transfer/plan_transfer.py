"""LRC-06e. Matched token replacement on the old geometry, then new rotated axes."""

import hashlib
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rotation"))
sys.path.insert(0, str(HERE.parent / "roles"))
import plan_roles as roles
import plan_rot as r
from plan_rot import h, p, d as d, require as require

PARENT = "506050fd81baeb9985b1dd0b100cf683f577032c"
OFFSET = 10000
FRAME_OFFSET = 63000
PANELS = ("paired", "new")
VECTORS = "ab5bb212b9b83ec34bc93fc6624870664868ac23eb778526ec05dd021ea44c02"
PLAN = "9e14a2687ce813c67535e32b1ea014fc79ea8eff067f4e289b82d1c61c14a6b0"
INPUTS = "b2d4cc8cbd589c08f3629663ca5ab94bb7c1cf70d4c89b31a0fec33995a15c1d"


def generate(tokenizer):
    return p.ordered(p.candidates(tokenizer), "06e/order")[:2560]


def build(vocab):
    source = r.manifest()
    require(
        len(vocab) == len(set(vocab)) == 2560
        and all(2 <= j <= 50276 for j in vocab)
        and set(vocab).isdisjoint(source["inventory"]),
        "U tokens",
    )
    translate = dict(zip(source["inventory"], vocab, strict=True))
    paired = dict(
        inventory=vocab,
        frames=[roles.switch(fr, translate, "UUU") for fr in source["frames"]],
    )
    fresh = h.make(p.ordered(vocab, "06e/new"), r.N, FRAME_OFFSET, r.SEED + OFFSET)
    return dict(paired=paired, new=fresh)


def check(panels):
    digest = hashlib.sha256()
    for name in PANELS:
        plan = panels[name]
        used = [set(), set()]
        seen = set()
        for i, f in itertools.product(range(96), range(8)):
            fr = p.frame(plan, i, f)
            used[f // 4].update(fr["tokens"])
            require(
                len(set(fr["tokens"])) == 68
                and len(set(fr["names"])) == 3
                and seen.isdisjoint(fr["names"]),
                "tokens",
            )
            seen.update(fr["names"])
            stems = [p.templates(fr, "u", *cell) for cell in r.LISTS]
            endings = [p.suffix(fr, 1, j) for j in range(len(r.QUERY))]
            require(
                all(
                    len(s) == 96
                    and s.count(fr["names"][0]) == s.count(fr["names"][1]) == 6
                    for s in stems
                ),
                "counts",
            )
            digest.update(p.serialize([name, i, f, stems, endings]))
        require(not used[0] & used[1] and seen.isdisjoint(set.union(*used)), "banks")
    return digest.hexdigest()


def manifest():
    path = HERE / "vocab.json"
    require(p.base.digest(path) == PLAN, "vocabulary hash")
    panels = build(json.loads(path.read_bytes()))
    require(check(panels) == INPUTS, "templates")
    return panels


if __name__ == "__main__":
    vocab = generate(Path(sys.argv[1]))
    print("templates", check(build(vocab)))
    loc = Path(sys.argv[2])
    with loc.open("xb") as fp:
        fp.write(p.serialize(vocab))
    print("vocabulary", p.base.digest(loc))
