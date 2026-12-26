"""Signed contrasts, frozen development choice and held-out decision for LRC-03H."""

import math
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heads
from heads import require

MODES = heads.BASIC + heads.EXTRA
HEADER = (
    "panel",
    "frame",
    "family",
    "tag",
    "state1",
    "state2",
    "query",
    *(m + "_" + part for m in MODES for part in ("lo", "top", "js")),
)
CRITERIA = ("J_clean", "all_above_half", "selected_above_half", "selected_minus_rest")


def index(panel, rows):
    """Orientations implied by state bits, including the opposite second ending."""
    out = []
    for i, (ident, seq) in enumerate(rows):
        sign = 1 if i < 40 else -1
        require(ident[2].endswith("_p" if i < 40 else "_q"), "ending order")
        if panel == "four_keys":
            m, n = [1 if state in (0, 3) else -1 for state in ident[3:5]]
            weights = (m, -m, n, -n, 0, 0, 0, 0, 0, 0)
            out.append(sign * weights[i % 10] / 4)
        else:
            weights = (1, -1, -0.25, -0.25, -0.25, -0.25, 0.25, 0.25, 0.25, 0.25)
            out.append(sign * ident[3] * weights[i % 10] / 2)
    require(len(out) == 80, "batch")
    return out


def signed(weights, lo):
    return math.fsum(t * v for t, v in zip(weights, lo, strict=True)) / 8


def effect(clean, changed):
    return (clean - changed) / 2


def select(batches):
    require(len(batches) == 88, "development sample")
    e = {m: mean(effect(s["clean"], s[m]) for s in batches) for m in heads.NAMES}
    h = max(range(8), key=lambda j: e[heads.NAMES[j]])
    return dict(panel="near", selected=h, effects=e)


def criteria(j, h):
    selected = effect(j["clean"], j[heads.NAMES[h]])
    return dict(
        J_clean=j["clean"],
        all_above_half=effect(j["clean"], j["all"]) - j["clean"] / 2,
        selected_above_half=selected - j["clean"] / 2,
        selected_minus_rest=selected - effect(j["clean"], j["rest"]),
    )


def decide(h, stats):
    require(set(stats) == set(CRITERIA), "primary fields")
    failed = [k for k in CRITERIA if stats[k]["low"] <= 0]
    return dict(
        panel="four_keys",
        selected=h,
        support=not failed,
        failed=failed,
        estimates=stats,
    )
