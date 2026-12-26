"""Frozen LRC-03H prompts, directions, readout groups and per-prompt pairing."""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lrc03c"))
import matched
from matched import spans, base, require

HERE = Path(__file__).resolve().parent
SEED = 2026122243
PANELS = ("near", "far", "four_keys")
NAMES = tuple("h" + str(i) for i in range(8))
BASIC = ("clean", "terminal", "all", *NAMES, "soft64")
EXTRA = ("rest", "key_k", "key_v", "key_kv", "spacers", "last_qkv", "h_soft64")
INPUTS = "66ec5dcfc52a8c3785d5850c0d5d55689651d7e0336d553281a9ea99dd1aec12"
LIBRARY = "f65fa451a89e572f066ed585214b237e1d79244eda7d7dac4f2092f72a74d3ab"
SIZE = {"near": 7040, "far": 7040, "four_keys": 28160}
ROWS = sum(SIZE.values())
PAIRS = {
    "near": ((0, 1), (2, 6), (3, 7), (4, 8), (5, 9)),
    "far": ((0, 1), (2, 6), (3, 7), (4, 8), (5, 9)),
    "four_keys": ((0, 1), (2, 3), (4, 7), (5, 8), (6, 9)),
}


def peer(panel):
    seq = [None] * 10
    for a, b in PAIRS[panel]:
        seq[a], seq[b] = b, a
    return tuple(seq)


def stages(panel):
    return BASIC if panel == "near" else BASIC + EXTRA


def batches(panel, plan):
    if panel == "four_keys":
        for x, y, rows in matched.batches(plan):
            _, task, tag = rows[0][0][:3]
            if task == "opposed" and tag.startswith("4_"):
                yield x, y, rows
    else:
        d = 1 if panel == "near" else 4
        require(panel in ("near", "far"), "unknown panel")
        for x, y, rows in spans.batches(plan):
            _, kind, tag = rows[0][0][:3]
            if kind == "pair_fragment" and tag.startswith(f"opposed_{d}x{d}_mixed_"):
                yield x, y, rows


def plans():
    b = spans.manifest()
    return dict(near=b, far=b, four_keys=matched.manifest())


def key_index(panel):
    return 3 if panel == "near" else 0


def inputs(layouts):
    h = hashlib.sha256()
    for panel in PANELS:
        n = 0
        pos = 80 + key_index(panel)
        other = peer(panel)
        for x, y, rows in batches(panel, layouts[panel]):
            for i, (ident, seq) in enumerate(rows):
                alt = rows[i - i % 10 + other[i % 10]][1]
                require(
                    len(seq) == 86
                    and seq[pos] != alt[pos]
                    and seq[:pos] == alt[:pos]
                    and seq[pos + 1 :] == alt[pos + 1 :],
                    "key-only",
                )
                require(212 not in seq and 212 not in (x, y), "token 212")
            n += len(rows)
            base.inputs_hash(rows, h)
        require(n == SIZE[panel], "sample size")
    return h.hexdigest()


if __name__ == "__main__":
    print(inputs(plans()))
