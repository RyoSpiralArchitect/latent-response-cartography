"""Generate IDs only. No forward pass. All random streams are explicit."""

import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
B = HERE.parent / "lrc00b"
P = HERE.parent / "lrc00"
N = 128
PROBES = 16
SEED = 2026122101
KINDS = ("reference", "x_only", "y_only", "xy_only", "f_only")


def archived():
    import torch

    used = set()
    for path, keys in [
        (P / "data" / f, cols)
        for f, cols in [
            ("double.csv", ["a", "b"]),
            ("143000_paired.csv", ["token"]),
            ("pc_test.csv", ["token"]),
            ("prefix.csv", ["token"]),
        ]
    ] + [(B / "confirm_ids.csv", ["a", "b"])]:
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                used.update(int(r[k]) for k in keys if r[k])
    pool = sorted(set(range(2, 50277)) - used)
    if len(pool) != 48579:
        raise ValueError("unexpected LRC-00-B pool")
    # Each archived template consumes at most 27 draws. Exclude a superset
    # even for smoke checks. K3/even draws X, FFF, Y, FFF, FFF, FFF.
    for base in (31000, 62000, 90000):
        for family in range(8):
            for sample in range(8):
                seed = base + family * 100 + sample
                draws = [
                    pool[i]
                    for i in torch.randperm(
                        len(pool), generator=torch.Generator().manual_seed(seed)
                    )[:27].tolist()
                ]
                used.update(draws)
                if seed == 62502:
                    legacy = [draws[0], draws[4], *draws[1:4], *draws[5:14]]
    return used, legacy


def generate():
    used, legacy = archived()
    pool = sorted(
        set(range(2, 50277)) - used,
        key=lambda i: hashlib.sha256(f"{SEED}/{i}".encode()).digest(),
    )

    def block(i):
        v = pool[i * 28 : (i + 1) * 28]
        return dict(
            a=v[0], b=v[1], x=v[2], y=v[3], fill=v[4:16], d=v[16:24], neutral=v[24:28]
        )

    return dict(
        seed=SEED,
        excluded=len(used),
        legacy=legacy,
        blocks=[block(i) for i in range(N + PROBES)],
    )


def panels(plan):
    for i, row in enumerate(plan["blocks"]):
        if i < N:
            yield "primary", i, row
        else:
            x, y, *fill = plan["legacy"]
            for tag, change in zip(
                KINDS, ({}, dict(x=x), dict(y=y), dict(x=x, y=y), dict(fill=fill))
            ):
                yield tag, i - N, {**row, **change}


def prefix(r, m, o):
    """m=0 replaces each displayed cue/answer with an unrelated pair."""
    if m == 0:
        a, x, b, y = r["neutral"]
        o = 1  # Neutral has no factorial order. Retain manifest order.
    else:
        a, b = r["a"], r["b"]
        x, y = (r["x"], r["y"]) if m == 1 else (r["y"], r["x"])
    pairs = [[a, x], [b, y]][::o] * 2
    return [t for i, p in enumerate(pairs) for t in p + r["fill"][3 * i : 3 * i + 3]]


if __name__ == "__main__":
    print(json.dumps(generate(), separators=(",", ":")))
