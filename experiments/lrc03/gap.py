"""Deterministic LRC-03 token layout. Construction uses no model outputs."""

import hashlib
import json
import re
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lrc02x"))
import cross as parent
from cross import base, require

HERE = Path(__file__).resolve().parent
SEED = 2026122203
N = 44
KINDS = ("tail_fragment", "tail_ascii", "word_ascii")
TASKS = ("opposed", "parallel")
MODES = ("adjacent", "same", "switch", "fresh")
ROWS = N * 3 * 2 * 4 * 2 * 2 * 80
PLAN = "da15107247469020064dc29a4d3e2298ecb3c0001860014ece7bb285e00ef7bc"
INPUTS = "c24f1c99ddc6aebaf14555d491031102a45bbaa2c2090ec47826a8ba78068735"


def ordered(ids, field):
    return sorted(
        ids, key=lambda i: hashlib.sha256(f"{SEED}/{field}/{i}".encode()).digest()
    )


def inventory(tok):
    used = base.exclusions()
    raw, tails, merges = base.fragments(tok, used)
    prior = base.manifest()
    prev = parent.manifest()
    for f in prior["frames"] + prior["probes"] + prev["frames"]:
        used.update(f["fill"] + f["keys"] + f.get("words", []) + f.get("word", []))
    pool = [
        i
        for i in range(2, 50254)
        if i not in used
        and re.fullmatch(" [a-z]{3,8}", tok.decode([i]))
        and tok.encode(tok.decode([i])).ids == [i]
    ]
    symbols = sorted({f["ascii"] for f in prior["frames"]})
    excluded = {t for f in prev["frames"] for t in f["fragment"]}
    require(
        len(pool) == 5143 and len(excluded) == 88 and len(symbols) == 19,
        "source inventory",
    )
    return raw, tails, merges, pool, symbols, excluded


def generate(tokenizer):
    from tokenizers import Tokenizer

    require(base.digest(tokenizer) == base.TOKENIZER, "tokenizer hash")
    tok = Tokenizer.from_file(str(tokenizer))
    raw, tails, merges, pool, symbols, taken = inventory(tok)
    words = iter(ordered(pool, "words"))
    frames = []
    for k, y in enumerate(ordered(tails.values(), "tail")):
        f = {
            label: [next(words) for _ in range(n)]
            for label, n in (
                ("keys", 10),
                ("fill", 24),
                ("gaps", 8),
                ("probe", 2),
                ("word", 2),
            )
        }
        f["tail"] = [212, y]
        f["ascii"] = ordered(symbols, f"ascii/{k}")[:2]
        leads = []
        for i in ordered(merges, f"fragment/{k}"):
            if (
                i in taken
                or y in merges[i]
                or tok.encode((raw[i] + raw[212]).decode()).ids != [i, 212]
            ):
                continue
            if all(
                tok.encode(tok.decode([q, i, z])).ids == [q, i, z]
                for q, z in product(f["keys"] + f["gaps"] + f["probe"], f["tail"])
            ):
                leads.append(i)
                if len(leads) == 2:
                    break
        require(len(leads) == 2, f"frame {k}: need two compatible fragments")
        taken.update(leads)
        f["fragment"] = leads
        frames.append(f)
    plan = dict(seed=SEED, frames=frames)
    check_tokenization(plan, tok, raw)
    return plan


def check_tokenization(plan, tok, raw):
    for x, y, rows in batches(plan):
        k, kind = rows[0][0][:2]
        if kind == "tail_ascii":
            # Byte completions after ASCII punctuation are the malformed control.
            for t, z in product(plan["frames"][k]["ascii"], (x, y)):
                require(
                    len(raw[t]) == 1
                    and raw[t][0] < 128
                    and len(raw[z]) == 1
                    and 128 <= raw[z][0] < 192,
                    "invalid-tail control",
                )
            continue
        for key, seq in rows:
            for z in (x, y):
                target = seq + [z]
                text = tok.decode(target)
                require(
                    "\ufffd" not in text and tok.encode(text).ids == target,
                    f"round trip {key} {z}",
                )


def batches(plan):
    """One readout batch has 4 example lists x 2 final fragments x 10 queries."""
    for k, f in enumerate(plan["frames"]):
        for kind, task, mode, probe, first in product(
            KINDS, TASKS, MODES, (0, 1), "pq"
        ):
            ans, conn = kind.split("_")
            x, y = f[ans]
            bridge = dict(zip("pq", f[conn], strict=True))
            w = f["probe"][probe]
            other = f["probe"][1 - probe]
            order = "pq" if first == "p" else "qp"
            rows = []
            for test in "pq":
                tag = f"{task}_{mode}_{probe}_{first}_{test}"
                for m, o in base.CELLS:
                    demo = []
                    for t in order * 2:
                        orientation = -m if task == "opposed" and t == "q" else m
                        for j in (0, 1)[::o]:
                            i = len(demo) // 7
                            key = f["keys"][j]
                            answer = (x, y)[::orientation][j]
                            g = {"same": w, "switch": other}.get(mode, f["gaps"][i])
                            start = [g, key] if mode == "adjacent" else [key, g]
                            demo.extend(
                                [
                                    *start,
                                    bridge[t],
                                    answer,
                                    *f["fill"][3 * i : 3 * i + 3],
                                ]
                            )
                    for q, label in zip(f["keys"], base.QUERIES, strict=True):
                        end = [w, q] if mode == "adjacent" else [q, w]
                        rows.append(
                            ((k, kind, tag, m, o, label), demo + end + [bridge[test]])
                        )
            yield x, y, rows


def inputs(plan):
    h = hashlib.sha256()
    n = 0
    for _, _, rows in batches(plan):
        base.inputs_hash(rows, h)
        n += len(rows)
    require(n == ROWS == 337920, "row count")
    return h.hexdigest()


def manifest():
    p = HERE / "frames.json"
    require(base.digest(p) == PLAN, "plan digest")
    plan = json.loads(p.read_bytes())
    require(inputs(plan) == INPUTS, "input digest")
    return plan


if __name__ == "__main__":
    result = generate(Path(sys.argv[1]))
    print(base.encoded(result), end="")
    print("Inputs", inputs(result), file=sys.stderr)
