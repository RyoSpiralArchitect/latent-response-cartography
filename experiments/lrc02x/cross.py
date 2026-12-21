"""Post-LRC-02 experiment. No network or weight access in the layout generator."""

import hashlib
import json
import re
import sys
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lrc02"))
import panel as base
from panel import require

HERE = Path(__file__).resolve().parent
SEED = 2026122103
N = 44
ROWS = N * 4 * 6 * 80
PLAN = "b53420fcb8d13d805cce81504d8fef5ec84ffb6db812f85f31c4886386d2f9b7"
INPUTS = "89c12cf2d85a696cf77c31d746f249c4802a5221d5be970b9deeb8a73b1c10c9"
KINDS = ("tail_fragment", "tail_ascii", "word_fragment", "word_ascii")
TASKS = ("single", "parallel", "opposed")


def ordered(ids, field):
    return sorted(
        ids, key=lambda i: hashlib.sha256(f"{SEED}/{field}/{i}".encode()).digest()
    )


def generate(tokenizer):
    from tokenizers import Tokenizer

    require(base.digest(tokenizer) == base.TOKENIZER, "tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    prior = base.manifest()
    used = base.exclusions()
    raw, fresh, merged = base.fragments(tok, used)
    for f in prior["frames"] + prior["probes"]:
        used.update(f["fill"] + f["keys"] + f.get("words", []))
    words = iter(
        ordered(
            [
                i
                for i in range(2, 50254)
                if i not in used
                and re.fullmatch(" [a-z]{3,8}", tok.decode([i]))
                and tok.encode(tok.decode([i])).ids == [i]
            ],
            "words",
        )
    )
    symbols = sorted({f["ascii"] for f in prior["frames"]})
    used_leads = set()
    frames = []
    for k, y in enumerate(ordered(fresh.values(), "y")):
        keys = [next(words) for _ in range(10)]
        ids = [
            i
            for i in merged
            if i not in used_leads
            and y not in merged[i]
            and tok.encode((raw[i] + raw[212]).decode()).ids == [i, 212]
        ]
        leads = []
        for i in ordered(ids, f"bridge/{k}"):
            if all(
                tok.encode(tok.decode([q, i, z])).ids == [q, i, z]
                for q, z in product(keys, [212, y])
            ):
                leads.append(i)
                if len(leads) == 2:
                    break
        require(len(leads) == 2, "two compatible fragments")
        used_leads.update(leads)
        frames.append(
            dict(
                keys=keys,
                fill=[next(words) for _ in range(24)],
                tail=[212, y],
                word=[next(words), next(words)],
                fragment=leads,
                ascii=ordered(symbols, f"ascii/{k}")[:2],
            )
        )
    plan = dict(seed=SEED, frames=frames)
    for _, _, batch in batches(plan):
        for (k, name, tag, m, o, q), seq in batch:
            if name in ("tail_fragment", "word_ascii"):
                for z in frames[k][name.split("_")[0]]:
                    text = tok.decode(seq + [z])
                    require(
                        "\ufffd" not in text and tok.encode(text).ids == seq + [z],
                        f"noncanonical completion {k} {name} {tag} {m} {o} {q} {z}",
                    )
    return plan


def mapping(task, bridge, m):
    return -m if task == "opposed" and bridge == "q" else m


def batches(plan):
    """Last two tag fields give first demonstration bridge and test bridge."""
    for k, f in enumerate(plan["frames"]):
        for kind in KINDS:
            answers, connectors = kind.split("_")
            x, y = f[answers]
            bridge = dict(zip("pq", f[connectors], strict=True))
            for task, first in product(TASKS, "pq"):
                order = first if task == "single" else ("pq" if first == "p" else "qp")
                rows = []
                for test in "pq":
                    tag = f"{task}_{first}_{test}"
                    for m, o in base.CELLS:
                        seq = []
                        for t in order * 2:
                            values = (x, y)[:: mapping(task, t, m)]
                            for j in (0, 1)[::o]:
                                # Three fillers per six-token example.
                                pos = 3 * (len(seq) // 6)
                                seq.extend(
                                    [
                                        f["keys"][j],
                                        bridge[t],
                                        values[j],
                                        *f["fill"][pos : pos + 3],
                                    ]
                                )
                        for lab, key in zip(base.QUERIES, f["keys"], strict=True):
                            rows.append(
                                ((k, kind, tag, m, o, lab), seq + [key, bridge[test]])
                            )
                yield x, y, rows


def inputs(plan):
    h = hashlib.sha256()
    n = 0
    for _, _, rows in batches(plan):
        base.inputs_hash(rows, h)
        n += len(rows)
    require(n == ROWS, "row count")
    return h.hexdigest()


def manifest():
    path = HERE / "frames.json"
    require(base.digest(path) == PLAN, "plan digest")
    plan = json.loads(path.read_bytes())
    require(inputs(plan) == INPUTS, "input digest")
    return plan


if __name__ == "__main__":
    a = generate(Path(sys.argv[1]))
    print(base.encoded(a), end="")
    print("Inputs", inputs(a), file=sys.stderr)
