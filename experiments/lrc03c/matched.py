"""LRC-03C. Independently reassign either of two equally demonstrated pairs."""

import hashlib
import json
import re
import sys
from itertools import permutations, product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lrc03b"))
import spans
from spans import gap, base, require

HERE = Path(__file__).resolve().parent
SEED = 2026122233
TASKS = ("opposed", "parallel")
DIST = (0, 1, 2, 4)
ORDERS = ("draw", "reverse")
QUERIES = ("a", "b", "c", "d", "u0", "u1", "u2", "u3", "u4", "u5")
COLUMNS = ("k", "task", "tag", "state_ab", "state_cd", "query", *base.COLUMNS[6:])
N = 44
ROWS = N * len(TASKS) * len(DIST) * len(ORDERS) * 4 * 80
PLAN = "4a6535a857f080046832bc27e278a4c8b9b228ae9e910dbec7a05c55c19b5df0"
INPUTS = "730e94c61ebcaf73222795ec5ba43a521b860ff7b071b63382d5105658a3ebba"


def catalog():
    """Index = 4 * pair + 2 * ending + key slot."""
    out = []
    for z in permutations(range(8)):
        if any(z[i] // 4 == z[i + 1] // 4 == z[i + 2] // 4 for i in range(6)):
            continue
        if any(
            (z[i] // 2) % 2 == (z[i + 1] // 2) % 2 == (z[i + 2] // 2) % 2
            for i in range(6)
        ):
            continue
        if any(
            z[i] // 4 == z[i + 1] // 4 and z[i] % 2 == z[i + 1] % 2 for i in range(7)
        ):
            continue
        if [j // 2 for j in z] == [j // 2 for j in reversed(z)]:
            continue
        if sorted(j // 2 for j in z[:4]) != list(range(4)):
            continue
        if [j // 2 for j in z[:4]] == [j // 2 for j in z[4:]]:
            continue
        out.append(z)
    return out


def words(tok):
    used = base.exclusions()
    old = base.manifest()
    panels = (
        old["frames"],
        old["probes"],
        gap.parent.manifest()["frames"],
        gap.manifest()["frames"],
        spans.manifest()["frames"],
    )
    for frames in panels:
        for f in frames:
            for field in (
                "keys",
                "fill",
                "words",
                "word",
                "gaps",
                "probe",
                "spacers",
                "fragment",
                "demo",
                "ascii",
                "tail",
                "pair",
            ):
                a = f.get(field, [])
                used.update(a if isinstance(a, list) else [a])
    pool = [
        i
        for i in range(2, 50254)
        if i not in used
        and re.fullmatch(" [a-z]{9,12}", tok.decode([i]))
        and tok.encode(tok.decode([i])).ids == [i]
    ]
    require(len(pool) == 3666, "pool")
    return sorted(
        pool, key=lambda i: hashlib.sha256(f"{SEED}/words/{i}".encode()).digest()
    )


def generate(tokenizer):
    from tokenizers import Tokenizer

    require(base.digest(tokenizer) == base.TOKENIZER, "tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    available = iter(words(tok))
    schedules = catalog()
    layouts = []
    for k, f in enumerate(spans.manifest()["frames"]):
        r = {
            name: [next(available) for _ in range(n)]
            for name, n in (("keys", 10), ("fill", 24), ("spacers", 36))
        }
        draw = min(
            schedules,
            key=lambda z: hashlib.sha256(f"{SEED}/layout/{k}/{z}".encode()).digest(),
        )
        r.update(fragment=f["fragment"], pair=f["pair"], draw=list(draw))
        layouts.append(r)
    plan = dict(seed=SEED, frames=layouts)
    for x, y, rows in batches(plan):
        for key, seq in rows:
            for end in (x, y):
                target = seq + [end]
                text = tok.decode(target)
                require(
                    "\ufffd" not in text and tok.encode(text).ids == target,
                    f"round trip {key} {end}",
                )
    return plan


def batches(plan):
    for k, f in enumerate(plan["frames"]):
        x, y = f["pair"]
        for task, d, order, cd in product(TASKS, DIST, ORDERS, range(4)):
            layout = f["draw"][:: 1 if order == "draw" else -1]
            demos = {}
            for ab in range(4):
                demo = []
                for i, j in enumerate(layout):
                    group, t, slot = j // 4, (j // 2) % 2, j % 2
                    state = (ab, cd)[group]
                    key = f["keys"][2 * group + (slot ^ (state // 2))]
                    swap = (state % 2) ^ (t if task == "opposed" else 0)
                    demo.extend(
                        [
                            *spans.slot(f, i, key, d),
                            f["fragment"][t],
                            f["pair"][slot ^ swap],
                            *f["fill"][3 * i : 3 * i + 3],
                        ]
                    )
                demos[ab] = demo
            rows = []
            for t, ab in product(range(2), range(4)):
                tag = f"{d}_{order}_{'pq'[t]}"
                for name, token in zip(QUERIES, f["keys"], strict=True):
                    rows.append(
                        (
                            (k, task, tag, ab, cd, name),
                            demos[ab] + spans.slot(f, 8, token, d) + [f["fragment"][t]],
                        )
                    )
            yield x, y, rows


def inputs(plan):
    h = hashlib.sha256()
    n = 0
    for _, _, rows in batches(plan):
        base.inputs_hash(rows, h)
        n += len(rows)
    require(n == ROWS == 225280, "panel length")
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
