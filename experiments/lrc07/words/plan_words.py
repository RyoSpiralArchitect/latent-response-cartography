"""Candidate inventory checks. No model or output-dependent selection."""

import hashlib
import itertools
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lrc06"))
import panel06 as h
from panel06 import p, require

N = 128
STYLES = {"colon": [27], "arrow": [5204], "gap": [426, 3736]}
LINE = 187


def inventory(path):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(path))
    old = p.excluded() | set(p.candidates(path)) | set(h.pool(path))
    clean = {
        i: tok.decode([i])
        for i in range(2, 50277)
        if i not in old and tok.encode(tok.decode([i])).ids == [i]
    }
    keys = p.ordered(
        [i for i, v in clean.items() if re.fullmatch("[A-Z][a-z]{2,18}", v)], "07/keys"
    )
    answers = p.ordered(
        [i for i, v in clean.items() if re.fullmatch(" [a-zA-Z]{2,18}", v)],
        "07/answers",
    )
    decoys = p.ordered(
        [i for i, v in clean.items() if re.fullmatch("[A-Z]{2,10}", v)], "07/decoys"
    )
    require(
        len(keys) >= N * 16 and len(answers) >= N * 16 and len(decoys) >= N * 4,
        "word counts",
    )
    return tok, keys[: N * 16], answers[: N * 16], decoys[: N * 4]


def precheck(path):
    tok, keys, answers, decoys = inventory(path)
    require(
        len(set(keys + answers + decoys)) == len(keys + answers + decoys),
        "word overlap",
    )
    for label, marker in STYLES.items():
        failures = 0
        for i, k in enumerate(keys + decoys):
            row = [k, *marker, answers[i % len(answers)], LINE, k, *marker]
            failures += int(tok.encode(tok.decode(row)).ids != row)
        print(label, len(keys + decoys), failures)


SEED = 207072000
PILOT = range(32)
TEST = range(32, 128)
SIGNS = (1, -1)
CELLS = tuple(itertools.product(("map", "split"), SIGNS, SIGNS))
MODES = ("probe", "literal")
PLAN = "e3bbc6d87eeab0fcf422a80f3e4a9d9534bbd40d1fd3678702c4135b6f7c1750"
TEMPLATES = "7c0182174d829facf1055af5a12a5b542cac84422d3ce7b46cdc35b6798034c0"
VERSION = "6a4d38eed519a7ad4505d7da152e8f90f889bd68"


def layout(keys, answers, decoys):
    return dict(keys=keys, answers=answers, decoys=decoys)


def design(obj, i):
    # Independent blocks each contain the full 8-by-2 pair/polarity crossing.
    block = i // 16
    code = p.ordered(range(16), f"07b/{block}/truth")[i % 16]
    target, flip = code // 2, SIGNS[code % 2]
    foil = p.ordered([j for j in range(8) if j != target], f"07b/{i}/foil")[0]
    keys = obj["keys"][16 * i : 16 * i + 16]
    decoys = obj["decoys"][4 * i : 4 * i + 4]
    frames = []
    for f in range(8):
        offset = 16 * i + 2 * f
        x, y = obj["answers"][offset : offset + 2]
        fr = p.design(71000 + i, f, range(68), [x, y, 0])
        frames.append(
            {k: fr[k] for k in ("names", "order", "book", "polarity", "split_sign")}
        )
    return dict(
        target=target, flip=flip, foil=foil, keys=keys, decoys=decoys, frames=frames
    )


def stem(plan, f, cell, style):
    # Borrow only the 12 example slots. A line consists of a key, punctuation, answer and newline.
    fr = plan["frames"][f]
    template = p.templates(dict(fr, tokens=list(range(68))), "u", *cell)
    lines = []
    for start in range(0, 96, 8):
        cue, ans = template[start + 2], template[start + 5]
        if cue >= 0:
            key = plan["decoys"][cue - 60]
        else:
            axis = (-cue - 5) % 2
            sign = 1 if cue in (-5, -6) else -1
            if axis == 0:
                position = 2 * plan["target"] + int(sign * plan["flip"] < 0)
            else:
                position = 2 * plan["foil"] + int(sign < 0)
            key = plan["keys"][position]
        lines.extend([key, *STYLES[style], ans, LINE])
    return lines


def check(obj, tok=None):
    ids = obj["keys"] + obj["answers"] + obj["decoys"]
    markers = {LINE, *itertools.chain.from_iterable(STYLES.values())}
    require(
        [len(obj[k]) for k in ("keys", "answers", "decoys")] == [2048, 2048, 512]
        and len(set(ids)) == len(ids)
        and set(ids).isdisjoint(markers)
        and all(2 <= j <= 50276 for j in ids),
        "word pool",
    )
    digest = hashlib.sha256()
    n = 0
    for i in range(N):
        plan = design(obj, i)
        for f, cell, style in itertools.product(range(8), CELLS, STYLES):
            fr = plan["frames"][f]
            x, y = fr["names"][:2]
            before = stem(plan, f, cell, style)
            step = len(STYLES[style]) + 3
            require(
                len(before) == 12 * step
                and before.count(x) == before.count(y) == 6
                and before.count(LINE) == 12,
                "line count",
            )
            a, b = plan["target"], plan["foil"]
            for j, key in enumerate(plan["keys"]):
                require(
                    before.count(key) == (2 if j // 2 in (a, b) else 0), "key exposure"
                )
            digest.update(
                p.serialize([i, f, cell, style, before, plan["keys"], STYLES[style]])
            )
            if tok is not None:
                for key in plan["keys"]:
                    seq = [*before, key, *STYLES[style]]
                    for extra in ([], [x], [y]):
                        row = seq + extra
                        require(
                            tok.encode(tok.decode(row)).ids == row,
                            f"text round-trip group {i} frame {f} style {style} key {key}",
                        )
                        n += 1
        if tok is not None and (i + 1) % 16 == 0:
            print("round trip", i + 1, n, flush=True)
    return digest.hexdigest(), n


def manifest():
    path = HERE / "inventory.json"
    require(p.base.digest(path) == PLAN, "token inventory")
    obj = json.loads(path.read_bytes())
    require(check(obj)[0] == TEMPLATES, "line templates")
    return obj


def counts(stage):
    n = 32 if stage == "pilot" else 96
    rows = {}
    if stage != "apply":
        rows.update({"solo.csv": 8 * n, "support.csv": 96 * 512})
    if stage != "calibrate":
        rows["test.csv"] = 96 * 256
    return rows


def reference(stage, styles):
    rows = []
    groups = PILOT if stage == "pilot" else TEST
    for i in [groups[0], groups[-1]]:
        if stage != "apply":
            rows.append([i, "solo", -1, "solo"])
        for style in styles:
            for f in {"pilot": (0, 4), "calibrate": (0,), "apply": (4,)}[stage]:
                rows.extend([i, style, f, arm] for arm in ("map", "split"))
    return rows


if __name__ == "__main__":
    tok, *data = inventory(Path(sys.argv[1]))
    obj = layout(*data)
    loc = Path(sys.argv[2])
    with loc.open("xb") as fp:
        fp.write(p.serialize(obj))
    print("inventory", p.base.digest(loc), flush=True)
    print("templates", check(obj, tok))
