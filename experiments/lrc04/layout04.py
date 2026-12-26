"""LRC-04 token schedules, unrelated keys, two candidate inventories and anchor controls."""

import hashlib
import json
import re
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lrc03h"))
import heads
from heads import base, require

HERE = Path(__file__).resolve().parent
SEED = 2026122704
FAMILIES = ("byte", "word")
GAPS = (0, 1, 2, 4)
ENDS = (1, 4)
ANCHORS = (0, 3)
N = 22
PLAN = "e57b27943e1f5c375263e99306274464d438188066867d280701845c09e7d8ea"
INPUTS = "b324048be017dfea48ef9e530aeadd6f28c7fac97752ba1d26dfb8fcbe8b5ad4"


def canonical(d, q):
    return d, q, 4 - d, 4 - q


GRID = tuple(canonical(d, q) for d, q in product(GAPS, repeat=2))
CORNERS = tuple(canonical(d, q) for d, q in product(ENDS, repeat=2))
CROSSED = tuple(product(ENDS, ENDS, ANCHORS, ANCHORS))
CELLS = GRID + tuple(c for c in CROSSED if c not in GRID)
ROWS = len(FAMILIES) * N * len(CELLS) * 80


def ordered(items, tag):
    return sorted(
        items, key=lambda i: hashlib.sha256(f"{SEED}/{tag}/{i}".encode()).digest()
    )


def old_ids():
    old = base.exclusions()

    def gather(x):
        if isinstance(x, int):
            old.add(x)
        elif isinstance(x, dict):
            for v in x.values():
                gather(v)
        elif isinstance(x, list):
            for v in x:
                gather(v)

    for path in [
        base.HERE / "panel.json",
        *(
            HERE.parent / exp / "frames.json"
            for exp in ("lrc02x", "lrc03", "lrc03b", "lrc03c")
        ),
    ]:
        gather(json.loads(path.read_bytes()))
    require(len(old) == 24815, "earlier vocabulary")
    return old


def make_pairs(tails):
    """Reuse the 44 byte IDs, pair none as in 02's left/right or 03B/03C."""
    old = base.manifest()
    prev = json.loads((heads.spans.HERE / "frames.json").read_bytes())
    blocked = {frozenset(f["pair"]) for f in prev["frames"]}
    blocked.update(frozenset(g[i : i + 2]) for g in old["groups"] for i in (0, 2))
    for j in range(1000):
        v = ordered(tails, f"pair/{j}")
        pairs = [v[k : k + 2] for k in range(0, len(v), 2)]
        if all(frozenset(p) not in blocked for p in pairs):
            return pairs
    raise ValueError("tail pairing")


def generate(tokenizer):
    from tokenizers import Tokenizer

    require(base.digest(tokenizer) == base.TOKENIZER, "tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    used = old_ids()
    raw, tails, _ = base.fragments(tok, base.exclusions())
    pool = [
        i
        for i in raw
        if i not in used
        and re.fullmatch(" [A-Z][a-z]{2,12}", tok.decode([i]))
        and tok.encode(tok.decode([i])).ids == [i]
    ]
    require(len(pool) == 4960, "capitalized token inventory")
    words = iter(ordered(pool, "words"))
    partial = set()
    for i, b in raw.items():
        if i in used:
            continue
        try:
            b.decode()
        except UnicodeDecodeError:
            partial.add(i)

    frames = []
    layouts = heads.spans.schedules()
    for k, pair in enumerate(make_pairs(tails.values())):
        f = {
            label: [next(words) for _ in range(n)]
            for label, n in (
                ("keys", 10),
                ("fill", 24),
                ("spacers", 36),
                ("extra", 3),
                ("words", 2),
                ("labels", 2),
            )
        }
        f["bytes"] = pair
        f["order"] = list(ordered(layouts, f"order/{k}")[0])
        if k % 2:
            f["order"] = [j ^ 2 for j in f["order"]]
        partial_ok = []
        for i in ordered(partial, f"fragments/{k}"):
            try:
                texts = [(raw[i] + raw[z]).decode() for z in pair]
            except UnicodeDecodeError:
                continue
            if not all(
                tok.encode(txt).ids == [i, z]
                and tok.decode([i, z]) == txt
                and "\ufffd" not in txt
                for txt, z in zip(texts, pair, strict=True)
            ):
                continue
            if all(
                tok.encode(tok.decode([a, i, z, b])).ids == [a, i, z, b]
                for a, z, b in product(
                    f["keys"] + f["spacers"][3::4], pair, (f["fill"][0], f["keys"][0])
                )
            ):
                partial_ok.append(i)
                if len(partial_ok) == 2:
                    break
        require(len(partial_ok) == 2, f"no valid fragments {k}")
        f["partial"] = partial_ok
        partial.difference_update(partial_ok)
        frames.append(f)
    plan = dict(seed=SEED, frames=frames)
    for ident, (x, y), seq in rows(plan):
        for ans in (x, y):
            ids = seq + [ans]
            txt = tok.decode(ids)
            require(
                "\ufffd" not in txt
                and tok.encode(txt).ids == ids
                and txt.encode() == b"".join(raw[i] for i in ids),
                f"encode/decode {ident} {ans}",
            )
    return plan


def candidates(f, family):
    require(family in FAMILIES, "unknown family")
    return (f["bytes"], f["partial"]) if family == "byte" else (f["words"], f["labels"])


def slot(f, i, token, t, z, gap, anchor):
    """Keep the four spacers in order in the 86-token grid. Offset a corner independently."""
    fillers = f["fill"][3 * i : 3 * i + 3] if i < 8 else []
    g = f["spacers"][4 * i : 4 * i + 4]
    before = g[: 4 - gap]
    if (gap, anchor) == (1, 0):
        if i < 8:
            fillers = before + fillers
        before = []
    if (gap, anchor) == (4, 3):
        before = fillers if i < 8 else f["extra"]
        fillers = []
    require(len(before) == anchor, "invalid anchor")
    out = [*before, token, *g[4 - gap :], t]
    if i < 8:
        out.extend([z, *fillers])
        require(len(out) == 10, "demo length")
    return out


def batch(f, family, cell):
    d, q, a, b = cell
    pair, term = candidates(f, family)
    demos = {}
    for m, o in base.CELLS:
        demo = []
        for i, j in enumerate(f["order"]):
            t = j // 2
            key = (j % 2) ^ (o < 0)
            z = pair[key ^ t ^ (m < 0)]
            demo.extend(slot(f, i, f["keys"][key], term[t], z, d, a))
        demos[m, o] = demo
    return [
        demos[m, o] + slot(f, 8, token, t, None, q, b)
        for t in term
        for m, o in base.CELLS
        for token in f["keys"]
    ]


def indices():
    return product("pq", base.CELLS, base.QUERIES)


def batches(plan):
    for k, f in enumerate(plan["frames"]):
        for family, cell in product(FAMILIES, CELLS):
            pair, _ = candidates(f, family)
            yield (k, family, *cell), pair, batch(f, family, cell)


def rows(plan):
    for ident, pair, seqs in batches(plan):
        for (t, (m, o), query), seq in zip(indices(), seqs, strict=True):
            yield (*ident, t, m, o, query), pair, seq


def inputs(plan):
    h = hashlib.sha256()
    distinct = set()
    for ident, pair, seq in rows(plan):
        _, _, d, q, a, b, t, m, o, key = ident
        require(
            len(seq) == 82 + b + q and 212 not in seq and 212 not in pair,
            "length or 212",
        )
        require(seq[-1] != seq[-2], "terminal")
        if (d, q) != (0, 0):
            require(
                all(seq[i : i + 2] != seq[-2:] for i in range(79)),
                "observed query suffix",
            )
        encoded = (" ".join(map(str, seq)) + "\n").encode("ascii")
        h.update(encoded)
        distinct.add(hashlib.sha256(encoded).digest())
    require(len(distinct) == ROWS == 98560 and len(CELLS) == 28, "unique input count")
    return h.hexdigest()


def manifest():
    p = HERE / "frames.json"
    require(base.digest(p) == PLAN, "frame hash")
    plan = json.loads(p.read_bytes())
    require(inputs(plan) == INPUTS, "input hash")
    return plan


if __name__ == "__main__":
    result = generate(Path(sys.argv[1]))
    print(base.encoded(result), end="")
    print("Inputs", inputs(result), file=sys.stderr)
