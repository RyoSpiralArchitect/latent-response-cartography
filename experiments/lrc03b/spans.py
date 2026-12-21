"""LRC-03B. Cross the demonstration and query gaps at a fixed token budget."""

import hashlib
import json
import sys
from itertools import permutations, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lrc03"))
import gap
from gap import base, require

HERE = Path(__file__).resolve().parent
SEED = 2026122213
KINDS = ("tail_fragment", "tail_ascii", "pair_fragment")
DIST = (0, 1, 2, 4)
ORDERS = ("regular", "mixed")
N = 44
ROWS = N * 3 * 2 * 4 * 4 * 2 * 80
PLAN = "300344d183c2a83d871700a47c05dffc4a6c29e72d6b10e97163fb6fb40779a6"
INPUTS = "c29e8d7ded9527b57b2f1297678e240b3e97c3811279438dfc099f85cce546a5"


def ordered(ids, field):
    return sorted(
        ids, key=lambda i: hashlib.sha256(f"{SEED}/{field}/{i}".encode()).digest()
    )


def schedules():
    choices = set()
    for seq in permutations((1, 2, 3, 0, 1, 2)):
        order = (0, *seq, 3)
        if all(a != b for a, b in zip(order, order[1:])) and order[:4] != order[4:]:
            choices.add(order)
    return sorted(choices)


def generate(tokenizer):
    from tokenizers import Tokenizer

    require(base.digest(tokenizer) == base.TOKENIZER, "tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    raw, tails, merges, pool, symbols, _ = gap.inventory(tok)
    prev = gap.manifest()
    used = {
        i
        for f in prev["frames"]
        for key in ("keys", "probe", "fill", "word", "gaps")
        for i in f[key]
    }
    leads = {i for f in prev["frames"] for i in f["fragment"]}
    words = ordered(set(pool) - used, "words")
    require(len(words) == 3119 and len(leads) == 88, "inventory")
    words = iter(words)
    ends = ordered(tails.values(), "tail")
    frames = []
    choices = schedules()
    for k, y in enumerate(ends):
        other = ends[k ^ 1]
        f = {
            label: [next(words) for _ in range(n)]
            for label, n in (("keys", 10), ("fill", 24), ("spacers", 36))
        }
        f["tail"] = [212, y]
        f["pair"] = [other, y]
        f["ascii"] = ordered(symbols, f"ascii/{k}")[:2]
        f["mixed"] = list(ordered(choices, f"schedule/{k}")[0])
        fragments = []
        for i in ordered(merges, f"fragment/{k}"):
            if (
                i in leads
                or set(merges[i]).intersection((other, y))
                or tok.encode((raw[i] + raw[212]).decode()).ids != [i, 212]
            ):
                continue
            if all(
                tok.encode(tok.decode([q, i, z])).ids == [q, i, z]
                for q, z in product(f["keys"] + f["spacers"], (212, other, y))
            ):
                fragments.append(i)
                if len(fragments) == 2:
                    break
        require(len(fragments) == 2, f"no compatible leads at frame {k}")
        f["fragment"] = fragments
        leads.update(fragments)
        frames.append(f)
    plan = dict(seed=SEED, frames=frames)
    for x, y, rows in batches(plan):
        if rows[0][0][1] == "tail_ascii":
            f = frames[rows[0][0][0]]
            for t, z in product(f["ascii"], (x, y)):
                require(
                    len(raw[t]) == 1
                    and raw[t][0] < 128
                    and len(raw[z]) == 1
                    and 128 <= raw[z][0] < 192,
                    "byte control",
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
    return plan


def slot(f, i, key, d):
    group = f["spacers"][4 * i : 4 * i + 4]
    group.insert(4 - d, key)
    return group


def batches(plan):
    for k, f in enumerate(plan["frames"]):
        for kind, schedule, first, d in product(KINDS, ORDERS, "pq", DIST):
            ans, conn = kind.split("_")
            x, y = f[ans]
            bridge = dict(zip("pq", f[conn], strict=True))
            order = "pq" if first == "p" else "qp"
            layout = [0, 1, 2, 3] * 2 if schedule == "regular" else f["mixed"]
            demos = {}
            for m, o in base.CELLS:
                demo = []
                for i, j in enumerate(layout):
                    t = order[j // 2]
                    a = (j % 2) if o > 0 else 1 - (j % 2)
                    z = (x, y)[:: (m if t == "p" else -m)][a]
                    demo.extend(
                        [
                            *slot(f, i, f["keys"][a], d),
                            bridge[t],
                            z,
                            *f["fill"][3 * i : 3 * i + 3],
                        ]
                    )
                demos[m, o] = demo
            for q in DIST:
                rows = []
                for test in "pq":
                    tag = f"opposed_{d}x{q}_{schedule}_{first}_{test}"
                    for m, o in base.CELLS:
                        for token, label in zip(f["keys"], base.QUERIES, strict=True):
                            rows.append(
                                (
                                    (k, kind, tag, m, o, label),
                                    demos[m, o] + slot(f, 8, token, q) + [bridge[test]],
                                )
                            )
                yield x, y, rows


def inputs(plan):
    h = hashlib.sha256()
    n = 0
    for _, _, batch in batches(plan):
        base.inputs_hash(batch, h)
        n += len(batch)
    require(n == ROWS == 675840, "count")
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
