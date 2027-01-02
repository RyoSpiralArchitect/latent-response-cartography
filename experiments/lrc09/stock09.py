"""Words for LRC-09, their roles, and what earlier experiments did with them. Reads stored files, never a model output.

usage: python stock09.py tokenizer.json
"""

import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / x) for x in ("lrc05", "lrc06/transfer", "lrc06/roles")]
from plan05 import ordered  # noqa: E402

SHAPE = "Ġ[A-Z][a-z]{1,17}"
KEYS, BESIDE, ANSWERS = 768, 1536, 1536


def text(tokenizer):
    vocab = json.loads(Path(tokenizer).read_text())["model"]["vocab"]
    return {i: t for t, i in vocab.items() if 2 <= i <= 50276}


def paired():
    """Words of the LRC-00-B pairs, which were measured alone and are not to be measured again."""
    out = set()
    for path in sorted((ROOT / "lrc00b").rglob("*solo.csv")):
        with path.open() as fp:
            for r in csv.DictReader(fp):
                out |= {int(r["a"]), int(r["b"])}
    return out


def stock(tokenizer):
    """Single tokens made of a space, one capital and 1 to 17 small letters."""
    names = text(tokenizer)
    every = [i for i, t in sorted(names.items()) if re.fullmatch(SHAPE, t)]
    old = paired()
    return {"every": every, "free": [i for i in every if i not in old]}


def deal(words):
    """Keys, words that stand beside them in the lists, and candidates for the map."""
    return words[:KEYS], words[KEYS : KEYS + BESIDE], words[KEYS + BESIDE :]


def roles(tokenizer):
    """Every word with a part in the lists, in hash order. No spelling has two roles."""
    names, s = text(tokenizer), stock(tokenizer)

    def spelled(ids):
        return {names[i].lstrip("Ġ").lower() for i in ids}

    def fresh(shape, taken):
        return [
            i
            for i, t in names.items()
            if re.fullmatch(shape, t) and not spelled([i]) & taken
        ]

    taken = spelled(s["every"])
    inventory = json.loads((ROOT / "lrc07/words/inventory.json").read_text())
    used = set(inventory["answers"])
    small = [i for i in fresh("Ġ[a-z]{2,18}", taken) if i not in used]
    answers = ordered(small, "09/answers")[:ANSWERS]
    large = fresh("Ġ[A-Z]{2,10}", taken | spelled(answers))
    keys, beside, candidates = deal(ordered(s["free"], "09/words"))
    return dict(
        keys=keys,
        beside=beside,
        candidates=candidates,
        answers=answers,
        decoys=ordered(large, "09/decoys"),
    )


def past():
    """What the earlier lists did with words: keys, asked words and answers of 07, answers and markers of 05 and 06."""
    import plan_roles
    import plan_transfer

    inventory = json.loads((ROOT / "lrc07/words/inventory.json").read_text())
    asked = set(inventory["keys"])
    with (ROOT / "lrc07/projection/prepared/queries.csv").open() as fp:
        for r in csv.DictReader(fp):
            asked |= {int(r["first"]), int(r["second"])}
    plan, convert = plan_roles.make(plan_roles.manifest())
    frames = [
        *plan_roles.p.manifest()["frames"],
        *(
            plan_roles.switch(f, convert, c)
            for f in plan["frames"]
            for c, _ in plan_roles.TRIALS
        ),
        *(f for p in plan_transfer.manifest().values() for f in p["frames"]),
    ]
    return {
        "key or asked word after examples (07b, 07c)": asked,
        "answer (07b, 07c)": set(inventory["answers"]),
        "answer or marker (05, 06d, 06e)": {n for f in frames for n in f["names"]},
    }


if __name__ == "__main__":
    s, r = stock(sys.argv[1]), roles(sys.argv[1])
    print("words of the shape", len(s["every"]))
    print("outside the LRC-00-B pairs", len(s["free"]))
    for name, ids in past().items():
        print(f"{name}: {len(ids & set(s['free']))} of {len(s['free'])}")
    for name, ids in r.items():
        print(name, len(ids))
    print("sha256", hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest())
