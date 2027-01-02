"""Cross the two translation coefficients, then hold each angle or radius fixed."""

import argparse
import hashlib
import itertools
import math
import sys
from pathlib import Path
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lrc07/reuse"))
import plan_reuse as old
from plan_reuse import a, p, r, require as require

PARENT = "a6dddfc6d7b7dae1a32cdb57bcbb2acf5f072c90"
PROTOCOL = "9f6407c33422436bc032005b625b16d933cabb2e"
SEED = 208080000
GROUPS, FRAMES = old.GROUPS, old.FRAMES
STYLES = ("short", "fresh", "padded")
METHODS = ("read", "turn")
ARMS = r.ARMS
PRIMARY = ("A", "B", "C", "D")
DISTANCES = (1 / 64, 1 / 8, 1 / 4, 1 / 2, 1 / math.sqrt(2))
M0, M1 = (math.sqrt(1 - h * h) for h in (DISTANCES[0], DISTANCES[-1]))
INVENTORY = HERE / "inputs.json"
DATA = HERE / "data"
RAW = ("output.csv", "labels.csv")
DRAW_COUNT = 20000


class Setting(NamedTuple):
    name: str
    m: float
    h: float
    ray: str
    scale: str

    @property
    def rho(self):
        return math.sqrt(self.m * self.m + self.h * self.h)


def settings():
    h0, h1 = DISTANCES[0], DISTANCES[-1]
    core = [
        Setting("A", M0, h0, "A", "unit"),
        Setting("B", M0, h1, "B", "high"),
        Setting("C", M1, h0, "C", "low"),
        Setting("D", M1, h1, "D", "unit"),
    ]
    grid = list(core)
    radii = {"low": core[2].rho, "unit": 1.0, "high": core[1].rho}
    for ray in core:
        for scale, rho in radii.items():
            if ray.scale != scale:
                k = rho / ray.rho
                grid.append(
                    Setting(
                        ray.name + "_" + scale, k * ray.m, k * ray.h, ray.name, scale
                    )
                )
    for prefix, mid in (("outer", M0), ("inner", M1)):
        for h in DISTANCES[1:-1]:
            grid.append(Setting(prefix + "_" + str(round(1 / h)), mid, h, "", ""))
    require(len({(q.m, q.h) for q in grid}) == 18, "18 distinct settings")
    return tuple(grid)


GRID = settings()
ACTIONS = {q.name + "_" + key: (q.name, key) for key in METHODS for q in GRID}
COUNT = len(GROUPS) * len(FRAMES) * len(STYLES) * len(r.LISTS)
ROWS = {"labels.csv": COUNT, "output.csv": COUNT * len(ACTIONS)}
PROMPTS = 2 * ROWS["output.csv"]


def layout(style):
    require(style in STYLES, "panel")
    return "padded" if style == "padded" else "short"


def frames():
    base = old.manifest()
    stock = p.ordered(old.w.manifest()["answers"], "07d/answers")
    used = {idx for fr in base.values() for idx in fr["names"][:2]}
    require(used == set(stock[:768]) and len(used) == 768, "old answers")
    fresh = {}
    for i, f in itertools.product(GROUPS, FRAMES):
        k = 768 + 8 * i + 2 * f
        original = base[i, f]
        # Only the four background keys are visible in a short list.
        fr = p.design(73000 + i, f, original["tokens"], [*stock[k : k + 2], 27])
        fr["tokens"] = original["tokens"].copy()
        fresh[i, f] = fr
    names = {idx for fr in fresh.values() for idx in fr["names"][:2]}
    require(len(names) == 768 and used.isdisjoint(names), "fresh answers")
    return dict(short=base, padded=base, fresh=fresh)


def assignments():
    # Keep 07d trial numbers for exact joins. Reserve new numbers for fresh.
    ids = old.assignments()
    new = p.ordered(range(old.COUNT, COUNT), "08/trial")
    for t, (i, f, cell) in zip(
        new, itertools.product(GROUPS, FRAMES, r.LISTS), strict=True
    ):
        ids[t] = i, f, ("fresh", *cell)
    require(set(ids) == set(range(COUNT)), "trial inventory")
    return ids


def label(t, key, fr):
    i, f, (style, arm, m, o) = key
    s = old.answer(fr, layout(style), (arm, m, o))
    return t, i, f, style, arm, m, o, s, *fr["names"][:2]


def actions():
    coeff = old.coefficients()
    result = {}
    for i in GROUPS:
        u = coeff[i, "map"]
        v = a.perpendicular(u)
        require(len(u) == 8 and (not any(u) or abs(math.hypot(*u) - 1) < 1e-11), "unit")
        require(
            abs(math.fsum(x * y for x, y in zip(u, v, strict=True))) < 1e-11, "turn"
        )
        result[i] = dict(read=u, turn=v)
    return result


def build():
    panels, ids, acts = frames(), assignments(), actions()
    h = hashlib.sha256()
    for trial in range(COUNT):
        i, f, (style, *cell) = ids[trial]
        form, fr = layout(style), panels[style][i, f]
        seq = old.stem(fr, form, cell)
        tails = [old.suffix(fr, form, j) for j in range(len(GRID) * 2)]
        require(
            len(seq) == (48 if form == "short" else 96)
            and all(seq.count(k) == 2 for k in (-1, -2, -3, -4)),
            "stem",
        )
        require(
            all([k for k in tail if k < 0] == [-j - 1] for j, tail in enumerate(tails)),
            "pair order",
        )
        h.update(p.serialize([label(trial, ids[trial], fr), seq, tails]))
    require(PROMPTS == 663552 and old.POINTS == 2 * len(GRID), "budget")
    record = dict(
        parent=PARENT,
        plan_commit=PROTOCOL,
        seed=SEED,
        groups=len(GROUPS),
        rows=ROWS,
        prompts=PROMPTS,
        direct_prompts=len(a.DIRECT)
        * len(STYLES)
        * len(ARMS)
        * len(METHODS)
        * old.POINTS,
        source_vectors=old.GEOMETRY,
        estimates_sha256=old.ESTIMATES,
        previous_templates=old.TEMPLATES,
        inputs_sha256=h.hexdigest(),
        directions_sha256=hashlib.sha256(p.serialize(acts)).hexdigest(),
        zeros=[i for i in GROUPS if not any(acts[i]["read"])],
        method_order=list(METHODS),
        geometry=[q._asdict() for q in GRID],
    )
    return panels, ids, acts, record


def manifest():
    result = build()
    require(INVENTORY.read_bytes() == r.d.encode(result[-1]), "frozen inputs")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    opt = cli.parse_args()
    record = build()[-1]
    with opt.out.open("xb") as fp:
        fp.write(r.d.encode(record))
    print(record["inputs_sha256"], PROMPTS)
