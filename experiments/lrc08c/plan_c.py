"""Shared fixed plan for the new precision, including a separate reference stream."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "lrc08b"
DATA = HERE / "data"
sys.path.insert(0, str(BASE))
import plan as q
from plan import require

PROTOCOL = "2d966286e4f86cd34b93781838893958c22e030d"
SOURCE = "20182c07ba226aa3072cdf539f74805d55650d87"
WIDTHS = (1, 16, 128, 1024)
BASE_INPUTS = 5477632
BRIDGE = 86016
RESERVE = 24480
EXTRA = q.MAX_Q - BASE_INPUTS - BRIDGE - RESERVE
CHECK_COST = 4 + 4 * len(WIDTHS)
FILES = (*q.FILES, "bridge.csv", "widths.csv")
WIDTH_HEADER = ("trial", "path", "left", "width", "tick", *q.RAW[2:])


def record():
    return dict(
        precision_plan=PROTOCOL,
        precision_source=SOURCE,
        precision_widths=list(WIDTHS),
        bridge_prompts=BRIDGE,
        adaptive_prompts_cap=EXTRA,
        reference_reservation=RESERVE,
        inventory_sha256=q.ev.sha(BASE / "inputs.json"),
        vectors_sha256=q.ev.sha(BASE / "vectors.json"),
        reference_softmax="float32",
        attention_softmax="float64",
        rotary_frequency="float32",
    )


def bounds(left, width):
    require(
        type(left) is type(width) is int and width in WIDTHS and 0 <= left < q.LIMIT,
        "interval",
    )
    start = left // width * width
    return start, start + width


def remaining(completed):
    require(type(completed) is int and 0 <= completed <= q.MAX_EDGES, "bracket count")
    return min(q.MAX_ADD, (EXTRA - CHECK_COST * completed) // 2)


def extra_cost(n, k):
    require(type(n) is int and 0 <= n <= remaining(k), "adaptive budget")
    return n * 2 + k * CHECK_COST
