"""LRC-04 measurement schedule and preregistered head contrasts (standard library)."""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout04 as l
from layout04 import require

MAIN = ("clean", "h2", "h7", "all")
DETAIL = (
    "h0",
    "h1",
    "h3",
    "h4",
    "h5",
    "h6",
    "rest2",
    "rest7",
    "terminal",
    "k2",
    "v2",
    "kv2",
    "k7",
    "v7",
    "kv7",
    "soft",
    "soft2",
    "soft7",
    "shift",
    "shift2",
    "shift7",
)
MODES = MAIN + DETAIL
IDS = ("frame", "family", "d", "q", "u", "v", "end", "mapping", "order", "query")
HEADER = (*IDS, *(m + "_" + p for m in MODES for p in ("lo", "top", "js")))
TOL = 1e-8
PARENT = "79168242f8ffacf60a5ee43851b67f8c1f30da14"
PLAN_COMMIT = "834c18072a9c194ecf3263b79b3381359e85d9b2"


def stages(cell):
    return MODES if tuple(cell) in l.CORNERS else MAIN


def direct(k, cell):
    if k not in (0, 21):
        return ()
    if tuple(cell) in l.CORNERS:
        return (
            "clean",
            "h2",
            "h7",
            "all",
            "kv2",
            "kv7",
            "shift",
            "shift2",
            "shift7",
            "soft",
            "soft2",
            "soft7",
        )
    if tuple(cell) in ((1, 1, 0, 0), (4, 4, 3, 3)):
        return MAIN
    return ()


def ref(mode):
    for name in ("soft", "shift"):
        if mode.startswith(name):
            return name
    return "clean"


def expected():
    return dict(
        experiment="LRC-04",
        parent=PARENT,
        plan_commit=PLAN_COMMIT,
        panel_sha256=l.PLAN,
        inputs_sha256=l.INPUTS,
        seed=l.SEED,
        lock_sha256=l.base.LOCK,
        tokenizer_sha256=l.base.TOKENIZER,
        weights_sha256=l.base.MODEL,
        source_sha256=l.heads.LIBRARY,
        attention_softmax="float32",
        precision_control="float64",
        position_shift=32,
        step=143000,
        threads=8,
        device="cpu",
        dtype="float64",
        max_allowed_logit_error=TOL,
    )


def polarity(t, mapping):
    return mapping if t == "p" else -mapping


def signed(odds):
    require(len(odds) == 80 and all(math.isfinite(x) for x in odds), "contrast inputs")
    values = []
    for j in range(8):
        v = odds[j * 10 : j * 10 + 10]
        m = polarity("pq"[j // 4], l.base.CELLS[j % 4][0])
        null = math.fsum(v[i] - v[i + 4] for i in range(2, 6)) / 4
        values.append(m * (v[0] - v[1] - null) / 2)
    return math.fsum(values) / 8


def estimates(scores):
    """Scores are J per mode. Rebase the two sensitivity checks separately."""
    out = {"J": scores["clean"]}
    for m in scores:
        if m != ref(m):
            out["E_" + m] = (scores[ref(m)] - scores[m]) / 2
    out["H"] = out["E_h7"] - out["E_h2"]
    for tag in ("soft", "shift"):
        if tag in scores:
            out["J_" + tag] = scores[tag]
            out["H_" + tag] = out["E_" + tag + "7"] - out["E_" + tag + "2"]
    return out


def winner(stats):
    if stats["J"]["low"] > 0:
        if stats["H"]["low"] > 0 and stats["E_h7"]["low"] > 0:
            return 7
        if stats["H"]["high"] < 0 and stats["E_h2"]["low"] > 0:
            return 2
    return None


def decide(wins):
    require(
        set(wins) == set(l.CELLS) and set(wins.values()) <= {2, 7, None},
        "decision fields",
    )

    def w(d, q):
        return wins[l.canonical(d, q)]

    diag = w(1, 1) == 7 and w(4, 4) == 2
    lookup = {
        (2, 7): "query",
        (7, 2): "examples",
        (2, 2): "both_near_for_7",
        (7, 7): "both_far_for_2",
    }
    pattern = lookup.get((w(1, 4), w(4, 1))) if diag else None
    disagree = [list(c) for c in l.CROSSED if wins[c] is None or wins[c] != w(*c[:2])]
    return dict(
        diagonal_support=diag,
        pattern=pattern,
        anchor_support=pattern is not None and not disagree,
        standard=[w(d, q) for d, q, _, _ in l.CORNERS],
        anchor_unresolved_or_different=disagree,
    )
