"""Checks of the LRC-00-B judgement code on constructed inputs. Standard library only.

No model and no measured data. Every table here is written by hand, with eligibility
derived from the constructed log-odds by the rules of protocol.md, so that the expected
labels, counts and verdicts follow from the protocol alone. The last checks drive the
analysis on made-up tables: smoke-sized ones that it must refuse, and a whole
confirmation attempt for the committed pairs.
"""

import contextlib
import csv
import importlib.util
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A
import freeze
import gate
from gate import MOVES, OFF

TARGET = A.TARGET
RUNS = ["A", "B", "D", "full"] + MOVES
COMMIT = "0123456789abcdef0123456789abcdef01234567"
BASE = dict(pc1=0.0, flip=0.0, rest=1.0, donor=0.5, rand=0.0, ratio_c=0.8)
# One frame: LO_A, LO_B, and LO_A - LO_full as a share of LO_A - LO_B.
SHAPES = {
    "ends": (6.0, -6.0, 1.0),  # both rules: each side wins by 6 nats
    "wide": (12.0, -12.0, 1.0),  # the same with twice the response difference
    "diff": (6.0, 3.0, 1.0),  # the responses differ by 3 nats, but B never wins
    "none": (0.5, -0.5, 1.0),  # the responses differ by 1 nat: not eligible
    "weak": (6.0, -6.0, 0.2),  # eligible, but a fifth of the difference passes the slot
    "edge": (6.0, -6.0, 0.25),  # exactly a quarter passes the slot
    "leak": (6.0, 3.5, 0.04),  # separated by 2.5 nats with S = 0.1: not eligible
    "limit": (1.0, -1.0, 0.5),  # every limit of both rules met exactly: sep 2, S 1
    "narrow": (1.0, -0.9375, 1.0),  # a sixteenth short of the separation, and of B's side
    "thin": (1.0, -1.0, 0.46875),  # S a sixteenth short of 1
}


def flags(row):
    """Eligibility of a pair-frame, restated from protocol.md."""
    a, b, s = row["lo_A"], row["lo_B"], row["lo_A"] - row["lo_full"]
    row.update(sep=a - b, mid=(a + b) / 2, s=s)
    if row["family"] in OFF:
        row["usable"] = int(a >= 1)
    else:
        row["eligible"] = int(a - b >= 2 and s >= 1)
        row["both_ends"] = int(a >= 1 and b <= -1 and s >= 1)
    return row


def frames(pair, design, shape=None, tokens=None, stage="explore", samples=8):
    """Pair-frame rows as gate.frames returns them, with chosen effects e per intervention.

    shape maps a family to the kind of each of its frames. A frame of kind "bad" failed its
    checks: it is in the panel with valid = 0 and nothing else. ratio_by gives a family its
    own ratio_c. Of the off-target frames, the first off_bad failed their checks; of the
    others, usable is the number whose A run prefers the right answer by at least 1 nat.
    """
    a_id, b_id = tokens or (str(1000 + pair), str(2000 + pair))
    blank = dict({"lo_" + run: None for run in RUNS}, valid=0, ratio_c=None)
    rows = []
    for family in TARGET:
        kinds = (shape or {}).get(family, ["ends"] * samples)
        for sample, kind in enumerate(kinds):
            row = dict(stage=stage, family=family, sample=sample, pair=pair, a=a_id, b=b_id)
            if kind == "bad":
                rows.append(dict(row, **blank))
                continue
            a, b, through = SHAPES[kind]
            s = through * (a - b)
            ratio = design.get("ratio_by", {}).get(family, design["ratio_c"])
            row.update(valid=1, lo_A=a, lo_B=b, lo_D=0.0, lo_full=a - s, ratio_c=ratio)
            row.update({"lo_" + m: a - design[m] * s for m in MOVES})
            rows.append(flags(row))
    lost = design.get("off_bad", 0)
    for k in range(2 * samples):
        row = dict(stage=stage, family=OFF[k % 2], sample=k // 2, pair=pair, a=a_id, b=b_id)
        if k < lost:
            rows.append(dict(row, **blank))
            continue
        base = 3.0 if k < lost + design.get("usable", 2 * samples) else 0.5
        row.update(valid=1, lo_A=base, lo_B=base, lo_D=base, lo_full=base, ratio_c=0.5)
        row.update({"lo_" + m: base + design.get("off", 0.1) for m in MOVES})
        rows.append(flags(row))
    return rows


def solo(pair, flicker=False, stay=False, tokens=None, stage="explore"):
    """Solo rows: pc1 lands on a third token, rest lands on B's token and near B.

    With stay, pc1 keeps A's token instead. With flicker, FP32 and FP64 disagree on pc1.
    A margin is zero exactly when the moved point's top token is that endpoint's.
    """
    a_id, b_id = tokens or (str(1000 + pair), str(2000 + pair))
    table = {}
    for precision in (32, 64):
        shared = dict(stage=stage, precision=precision, pair=pair, a=a_id, b=b_id)
        shared.update(top_a="1", top_b="2", js_ab=0.5, d_norm=10.0 + pair % 50)
        shared.update(ratio=0.5 + pair % 50 / 1000, entropy_a=3 + pair % 50 / 100, entropy_b=4 - pair % 50 / 100)
        third = "2" if flicker and precision == 32 else "1" if stay else "3"
        table[precision, pair, "pc1"] = dict(
            shared,
            mode="pc1",
            top=third,
            margin_a=0.0 if third == "1" else 1.0,
            margin_b=0.0 if third == "2" else 1.0,
            js_a=0.01 if stay else 0.2,
            js_b=0.3,
        )
        table[precision, pair, "rest"] = dict(
            shared, mode="rest", top="2", margin_a=2.0, margin_b=0.0, js_a=0.5, js_b=0.01
        )
    return table


def panel(designs, shape=None, **kinds):
    """The rows and the solo table of one pair per design."""
    rows, words = [], {}
    for pair, d in enumerate(designs):
        rows += frames(pair, d, shape(pair) if callable(shape) else shape)
        words.update(solo(pair, **{k: v(pair) for k, v in kinds.items()}))
    return rows, words


def tags(result):
    return {
        (name, component, end): sorted(
            Counter(
                u[name][end] for u in result["units"] if u["component"] == component and u[name][end]
            ).items()
        )
        for name in ("h1", "h2")
        for component in A.CONTROL
        for end in A.ENDS
    }


def close(x, y):
    return abs(x - y) < 5e-5


def stops(call, text=""):
    """Does the call end with SystemExit, with this text in its message?"""
    try:
        call()
    except SystemExit as stop:
        return text in str(stop.code)
    return False


def parts():
    s = A.status
    assert [s("A", e, 0.0) for e in (-0.21, -0.2, 0.2, 0.25, 0.3, 1.2, 1.21)] == [
        "reverse", "agree", "agree", "boundary", "differ", "differ", "overshoot"
    ]
    assert [s("B", e, 0.0) for e in (-0.21, -0.2, 0.7, 0.75, 0.8, 1.2, 1.21)] == [
        "reverse", "differ", "differ", "boundary", "agree", "agree", "overshoot"
    ]
    # The margin over the control, on values that binary floating point holds exactly.
    assert s("A", 0.5, 0.375) == "control" and s("A", 0.5, 0.25) == "differ"
    assert s("B", 1.0, 0.875) == "control" and s("B", 1.0, 0.75) == "agree"
    assert s("A", 0.1, 0.1) == "agree" and s("B", 0.5, 0.5) == "differ"  # no control needed
    # Comparisons are made in FP64 without a tolerance. 0.45 - 0.25 is the double 0.2,
    # which is enough. 1.0 - 0.8 falls one rounding step short of it, which is not.
    assert 0.45 - 0.25 == 0.2 and s("A", 0.45, 0.25) == "differ"
    assert 1.0 - 0.8 < 0.2 and s("B", 1.0, 0.8) == "control"

    t = A.task_label
    assert t(["agree", "agree"]) == ("agree", "") and t(["differ"] * 3) == ("differ", "")
    assert t(["agree"]) == ("undecided", "too few valid families")
    assert t(["agree", "reverse"])[1] == t(["overshoot", "control"])[1] == "out of range"
    assert t(["agree", "control", "boundary"])[1] == "not apart from the control"
    assert t(["agree", "boundary"])[1] == "boundary"
    assert t(["agree", "differ"])[1] == "families disagree"

    c = A.combine
    assert c(["agree", "agree"]) == ("agree", "")
    assert c(["differ", "agree"]) == ("differ", "split across tasks")
    assert c(["differ", "undecided"]) == ("differ", "")
    assert c(["agree", "undecided"]) == c(["undecided", "undecided"]) == ("undecided", "")
    assert c(["differ"]) == ("differ", "single task") and c([]) == ("undecided", "")

    rows = solo(0)
    assert A.word("A", rows[32, 0, "pc1"], rows[64, 0, "pc1"]) == ("different", False)
    assert A.word("B", rows[32, 0, "rest"], rows[64, 0, "rest"]) == ("same", True)
    assert A.word("A", rows[32, 0, "rest"], rows[64, 0, "rest"]) == ("different", False)
    # The margin of 0.1 and the nearness of a tenth of JS(A, B) are both inclusive.
    edge = dict(rows[64, 0, "pc1"], margin_a=0.1, js_ab=1.0, js_a=0.1)
    assert A.word("A", rows[32, 0, "pc1"], edge) == ("different", True)
    assert A.word("A", rows[32, 0, "pc1"], dict(edge, margin_a=0.09))[0] == "close call"
    assert A.word("A", rows[32, 0, "pc1"], dict(edge, js_a=0.125)) == ("different", False)
    rows = solo(0, flicker=True)  # FP32 and FP64 disagree about the moved point
    assert A.word("B", rows[32, 0, "pc1"], rows[64, 0, "pc1"])[0] == "close call"
    assert A.word("A", rows[32, 0, "pc1"], rows[64, 0, "pc1"])[0] == "different"

    lo, hi = A.clopper_pearson(0, 20)
    assert lo == 0 and close(hi, 1 - 0.025 ** (1 / 20))
    lo, hi = A.clopper_pearson(10, 20)
    assert close(lo, 0.27196) and close(hi, 0.72804)
    lo, hi = A.clopper_pearson(20, 20)
    assert close(lo, 0.025 ** (1 / 20)) and hi == 1

    z = {1: [0, 0], 2: [0.5, 0], 3: [0.4, 0], 4: [0.4, 0], 5: [3, 3], 6: [0.9, 0.9], 7: [0.1, 0]}
    assert A.match([1, 2], [3, 4, 5], z) == [(1, 3), (2, 4)]  # ties go to the smaller pair
    assert A.match([1], [5], z) == []  # outside the caliper
    assert A.match([2, 1], [6], z) == [(1, 6)]  # ascending order of the treated pairs
    assert A.match([1], [3, 7], z) == [(1, 7)]  # a later control that is strictly nearer
    assert A.match([1], [8], {1: [0, 0], 8: [1.0, 0]}) == [(1, 8)]  # 1 SD is inside
    assert A.match([1], [8], {1: [0, 0], 8: [1.0000001, 0]}) == []
    assert A.match([1], [8], {1: [0, 0], 8: [0, -1.0000001]}) == []  # on every covariate

    # The bootstrap as the protocol words it, written out again: random.Random(99000),
    # randrange for each index, 10,000 medians, the 501st and the 9,500th in ascending order.
    uneven = [-0.3, -0.1, 0.0, 0.05, 0.1, 0.12, 0.2, 0.25, 0.3, 0.4, 0.6, 0.9]
    for values in (list(range(12)), [0.3, -1.0, 2.5, 0.0, 0.7, 0.2, 1.1], [0.5] * 10, uneven):
        rng = random.Random(99000)
        medians = sorted(
            median(values[rng.randrange(len(values))] for _ in values) for _ in range(10000)
        )
        assert A.bootstrap(values) == (medians[500], medians[9499])
    assert A.bootstrap(list(range(12))) == (3.0, 8.0)  # also computed outside this code
    assert A.bootstrap([0.5] * 10) == (0.5, 0.5)
    assert A.bootstrap(uneven) == UNEVEN
    # Two lists on which neighbouring ranks differ: the 501st median is told from the 500th,
    # and the 9,500th from the 9,501st.
    grid = lambda k: [((i * i * k + 7 * i) % 1021) / 1024 for i in range(24)]
    assert A.bootstrap(grid(53))[0] == 0.2744140625  # the 500th is 0.27197265625
    assert A.bootstrap(grid(7))[1] == 0.54150390625  # the 9,501st is 0.5478515625

    v = A.verdict
    assert v(["x"], 100, 50) == "withheld: x" and v([], 19, 19).startswith("withheld: 19")
    assert v([], 20, 10) == "observed" and v([], 30, 9).startswith("not observed")
    assert v([], 20, 10, ["K"]) == "observed (single task: K)"
    assert v([], 30, 9, ["C"]).endswith("(single task: C)")
    assert v(["x"], 100, 50, ["C"]) == "withheld: x (single task: C)"
    assert v(["x"], 0, 0, []) == "withheld: x"


UNEVEN = (0.05, 0.30000000000000004)  # medians of resamples: no values of the list itself


def whole():
    designs = (
        [dict(BASE)] * 30  # pc1 leaves the function at A, rest carries it to B
        + [dict(BASE, rest=0.4, donor=0.1)] * 5  # rest stops short of B
        + [dict(BASE, short=True)] * 3  # four eligible frames per family
        + [dict(BASE, off=8.0)] * 2  # off-target contexts move as much as the targets
        + [dict(BASE, usable=7)] * 2  # seven usable off-target frames
        + [dict(BASE, usable=8)] * 1  # eight: enough
        + [dict(BASE, flicker=True)] * 2  # FP32 and FP64 disagree on the moved point
        + [dict(BASE, pc1=0.25)] * 2  # between the bands at A
        + [dict(BASE, rest=1.0, donor=0.9)] * 2  # rest is not apart from its control
    )
    short = {family: ["ends"] * 4 + ["none"] * 4 for family in TARGET}
    rows, words = panel(
        designs,
        lambda pair: short if designs[pair].get("short") else None,
        flicker=lambda pair: designs[pair].get("flicker", False),
    )
    for rule in A.RULES:  # every eligible frame here satisfies both rules
        r = A.analyse(rows, words, rule)
        assert r["tasks"] == ["C", "K"] and not r["withheld"]
        # rest has an "A differ" or "B agree" label in every pair but the 3 short ones and
        # the 2 whose control follows it: 44. The off-target check removes 2 + 2 of them.
        assert r["specific"] == {"pc1": (0, 0), "rest": (4, 44)}
        got = tags(r)
        # pc1 lands on a third token: a word that differs from both endpoints.
        assert got["h1", "pc1", "A"] == [("case", 44), ("function undecided", 5)]
        assert got["h1", "pc1", "B"] == [
            ("candidate", 44), ("function undecided", 3), ("word close call", 2)
        ]
        # rest lands on B's token. Against A it is a different word, but a small move here.
        assert got["h1", "rest", "A"] == [("function undecided", 9), ("small move", 40)]
        assert got["h1", "rest", "B"] == []
        # Undecided: 3 short, 2 + 2 non-specific, 2 not apart from the control.
        assert got["h2", "rest", "B"] == [
            ("candidate", 35), ("case", 5), ("function undecided", 9)
        ]
        assert got["h2", "pc1", "B"] == [("word close call", 2)]
        assert got["h2", "pc1", "A"] == got["h2", "rest", "A"] == []
        assert r["verdict"]["h1"] == "observed"
        assert r["verdict"]["h2"] == "not observed; 95% upper bound on the proportion 0.268"
        # Four eligible frames make no valid family: such a transplant has no movement.
        big = Counter((u["component"], u["big"]) for u in r["units"])
        assert big == {("pc1", True): 46, ("rest", False): 46, ("pc1", None): 3, ("rest", None): 3}

    # Five eligible frames of eight make a valid family.
    five = {family: ["ends"] * 5 + ["none"] * 3 for family in TARGET}
    rows, words = panel([BASE] * 6, five)
    r = A.analyse(rows, words, "eligible")
    assert all(v[f]["frames"] == 5 for v in r["values"].values() for f in TARGET)
    assert {u["frames"] for u in r["units"]} == {30}
    assert {u["function"]["A"] for u in r["units"] if u["component"] == "pc1"} == {("agree", "")}

    # The two rules part: in the recall families the responses differ by 3 nats, but the B
    # run never prefers its own answer. The difference rule judges both tasks. Under the
    # both-ends rule no recall frame is eligible, and the copy task alone is judged.
    recall = {family: ["diff"] * 8 for family in TARGET[3:]}
    rows, words = panel([BASE] * 24, recall)
    r = A.analyse(rows, words, "eligible")
    assert r["tasks"] == ["C", "K"] and r["verdict"]["h1"] == "observed"
    assert {u["function"]["A"] for u in r["units"] if u["component"] == "pc1"} == {("agree", "")}
    r = A.analyse(rows, words, "both_ends")
    assert r["tasks"] == ["C"] and r["kept"]["K"] == []
    assert [f["note"].strip() for f in r["families"]] == [""] * 3 + ["<- condition 1"] * 3
    assert {u["function"]["A"] for u in r["units"] if u["component"] == "pc1"} == {
        ("agree", "single task")
    }
    assert r["verdict"]["h1"] == "observed (single task: C)"
    assert r["verdict"]["h2"] == "not observed; 95% upper bound on the proportion 0.142 (single task: C)"

    # Condition 5 for the whole experiment: withheld when more than half of the transplants
    # with an "A differ" or "B agree" label are non-specific. Exactly half is not enough.
    for lost, held in ((12, False), (13, True)):
        rows, words = panel([dict(BASE, off=8.0)] * lost + [BASE] * (24 - lost), recall)
        message = f"condition 5: {lost} of 24 rest transplants are non-specific"
        for rule, scope in (("eligible", ""), ("both_ends", " (single task: C)")):
            r = A.analyse(rows, words, rule)
            assert r["specific"] == {"pc1": (0, 0), "rest": (lost, 24)}
            assert r["withheld"] == ([message] if held else [])
            if held:
                assert r["verdict"]["h1"] == r["verdict"]["h2"] == "withheld: " + message + scope
            else:
                assert r["verdict"]["h1"] == "observed" + scope
    # Condition 5 for one transplant: an off-target movement of half the on-target movement
    # is already non-specific. rest moves 12 nats on target here.
    rows, words = panel([dict(BASE, off=6.0), dict(BASE, off=5.5)] + [BASE] * 22)
    r = A.analyse(rows, words, "eligible")
    seen = {u["pair"]: u for u in r["units"] if u["component"] == "rest"}
    assert (seen[0]["moved"], seen[0]["off"], seen[0]["nonspecific"]) == (12.0, 6.0, True)
    assert (seen[1]["moved"], seen[1]["off"], seen[1]["nonspecific"]) == (12.0, 5.5, False)

    # Frames that failed their checks are in no tally. C1 has no valid frame left and goes
    # by condition 1. K1 keeps four frames: the family stays, but four frames make it no
    # valid family of any transplant. Nine failed off-target frames leave seven usable.
    failed = {"C1": ["bad"] * 8, "K1": ["bad"] * 4 + ["ends"] * 4}
    rows, words = panel([dict(BASE, off_bad=9)] * 12 + [dict(BASE, off_bad=8)] * 12, failed)
    r = A.analyse(rows, words, "eligible")
    families = {f["family"]: f for f in r["families"]}
    assert (families["C1"]["frames"], families["C1"]["mu"]) == (0, None)
    assert families["C1"]["note"].strip() == "<- condition 1"
    assert (families["K1"]["frames"], families["K1"]["eligible"]) == (96, 96)
    assert r["kept"] == {"C": ["C2", "C3"], "K": ["K1", "K2", "K3"]} and r["tasks"] == ["C", "K"]
    assert all(sorted(v) == ["C2", "C3", "K2", "K3"] for v in r["values"].values())
    assert Counter(u["off_frames"] for u in r["units"]) == {7: 24, 8: 24}
    assert r["specific"] == {"pc1": (0, 0), "rest": (12, 24)} and not r["withheld"]

    # Condition 1 keeps a family whose pair-frames are eligible exactly by half, and
    # condition 3 keeps one whose mediation ratio is exactly 0.25.
    half = {"K3": ["ends"] * 4 + ["none"] * 4, "C3": ["edge"] * 8}
    rows, words = panel([BASE] * 24, half)
    families = {f["family"]: f for f in A.analyse(rows, words, "eligible")["families"]}
    assert (families["K3"]["eligible"], families["K3"]["frames"], families["K3"]["note"]) == (96, 192, "")
    assert (families["C3"]["mu"], families["C3"]["note"]) == (0.25, "")
    less = dict(half, K3=["ends"] * 3 + ["none"] * 5)
    rows, words = panel([BASE] * 24, lambda pair: half if pair else less)
    families = {f["family"]: f for f in A.analyse(rows, words, "eligible")["families"]}
    assert (families["K3"]["eligible"], families["K3"]["note"].strip()) == (95, "<- condition 1")

    # One recall family survives, so the recall task is withheld. That family is still a
    # valid family of each transplant: its frames stay in the pools of conditions 4 and 5.
    lone = {"K2": ["none"] * 8, "K3": ["none"] * 8}
    rows, words = panel([BASE] * 24, lone)
    r = A.analyse(rows, words, "eligible")
    assert r["tasks"] == ["C"] and r["kept"]["K"] == ["K1"]
    assert all(sorted(v) == ["C1", "C2", "C3", "K1"] for v in r["values"].values())
    assert {u["frames"] for u in r["units"]} == {32}
    assert all(set(u["label"]) == {("A", "C"), ("B", "C")} for u in r["units"])
    # That reading can decide a verdict. Two copy families are valid, with five frames each
    # at ratio_c 0.45 and 0.75: their median is 0.6. The eight frames of the lone recall
    # family, at 0.25, pull the median of the pool to 0.45. So pc1 is a large move without
    # them and a small one with them, and rest the other way round. The code before
    # protocol v0.7 left them out.
    lone = {
        "C1": ["ends"] * 5 + ["none"] * 3,
        "C2": ["ends"] * 5 + ["none"] * 3,
        "C3": ["ends"] * 4 + ["none"] * 4,
        "K2": ["none"] * 8,
        "K3": ["none"] * 8,
    }
    rows, words = panel([dict(BASE, ratio_by=dict(C1=0.45, C2=0.75, K1=0.25))] * 24, lone)
    now, before = (A.analyse(rows, words, "eligible", pool=p) for p in ("surviving", "judged"))
    assert now["tasks"] == before["tasks"] == ["C"] and now["kept"]["K"] == ["K1"]
    assert {(u["frames"], u["share"]) for u in now["units"]} == {(18, 0.45)}
    assert {(u["frames"], u["share"]) for u in before["units"]} == {(10, 0.6)}
    assert tags(now)["h1", "pc1", "A"] == [("small move", 24)]
    assert tags(now)["h1", "rest", "A"] == [("candidate", 24)]
    assert tags(before)["h1", "pc1", "A"] == [("case", 24)]
    assert tags(before)["h1", "rest", "A"] == [("small move", 24)]
    upper = f"{1 - 0.025 ** (1 / 48):.3f}"
    assert now["verdict"]["h1"] == f"not observed; 95% upper bound on the proportion {upper} (single task: C)"
    assert before["verdict"]["h1"] == "observed (single task: C)"
    assert now["verdict"]["h2"] == before["verdict"]["h2"]
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        A.report(now, A.compare(now, words), before)
    assert (
        "with the valid families of the judged task only (the code before protocol v0.7): "
        "candidates 48, cases 24, verdict: observed (single task: C)"
    ) in text.getvalue()

    # Condition 4. A component is a large move when it carries more than half of the squared
    # distance: pc1 when ratio_c > 0.5, rest when ratio_c < 0.5. At exactly half, neither.
    rows, words = panel([dict(BASE, ratio_c=x) for x in (0.5, 0.75, 0.25) for _ in range(8)])
    r = A.analyse(rows, words, "eligible")
    for component, sizes, moved in (
        ("pc1", [False, True, False], "case"),  # the word differs from A, the function agrees
        ("rest", [False, False, True], "candidate"),  # the word differs, and so does the function
    ):
        units = [u for u in r["units"] if u["component"] == component]
        assert [u["big"] for u in units] == [x for x in sizes for _ in range(8)]
        assert [u["h1"]["A"] for u in units] == [moved if x else "small move" for x in sizes for _ in range(8)]

    # Conditions 4 and 5 pool the eligible frames of the valid families, not the families'
    # medians. Two families have eight frames at ratio_c 0.9 with 12 nats of response
    # difference. Three have five frames at 0.1 with 24 nats. The median over the 31
    # frames is 0.9 and 12 nats. The median of the five family medians would be 0.1 and 24.
    uneven = {f: ["wide"] * 5 + ["none"] * 3 for f in ("C3", "K1", "K2")}
    uneven["K3"] = ["none"] * 8
    design = dict(BASE, off=9.0, ratio_by=dict(C1=0.9, C2=0.9, C3=0.1, K1=0.1, K2=0.1))
    rows, words = panel([design] * 24, uneven)
    r = A.analyse(rows, words, "eligible")
    assert r["kept"]["K"] == ["K1", "K2"] and r["tasks"] == ["C", "K"]
    assert {(u["frames"], u["share"]) for u in r["units"]} == {(31, 0.9)}
    assert {u["big"] for u in r["units"] if u["component"] == "pc1"} == {True}
    # rest moves 12 nats over the pool, and 9 nats off target is more than half of that.
    assert {(u["moved"], u["nonspecific"]) for u in r["units"] if u["component"] == "rest"} == {(12.0, True)}

    # Mediation. C3 passes a fifth of the response difference through the slot: condition 3
    # removes it under either rule. In C2 half of the frames are separated without passing
    # anything through the slot. They count for the difference rule's ratio only.
    mixed = {"C2": ["ends"] * 4 + ["leak"] * 4, "C3": ["weak"] * 8}
    rows, words = panel([BASE] * 24, mixed)
    for rule, ratio in (("eligible", 0.52), ("both_ends", 1.0)):
        r = A.analyse(rows, words, rule)
        families = {f["family"]: f for f in r["families"]}
        assert close(families["C2"]["mu"], ratio) and families["C2"]["eligible"] == 96
        assert close(families["C3"]["mu"], 0.2) and families["C3"]["note"].strip() == "<- condition 3"
        assert r["kept"]["C"] == ["C1", "C2"] and r["tasks"] == ["C", "K"]

    # No response separates anywhere: no family survives and both hypotheses are withheld.
    rows, words = panel([BASE] * 24, {family: ["none"] * 8 for family in TARGET})
    for rule in A.RULES:
        r = A.analyse(rows, words, rule)
        assert r["tasks"] == [] and not any(r["kept"].values())
        assert all(v.startswith("withheld: no task") for v in r["verdict"].values())


def matched():
    """The matched comparison: on whole panels, then on its own inputs."""
    # pc1 changes the top token in the even pairs and keeps it in the odd ones. Neighbouring
    # pairs lie inside the calipers, and each changed pair has its effect shifted alike.
    for shift, statement in [(0.1, "interval inside +-0.15"), (0.5, "interval not inside +-0.15")]:
        rows, words = panel(
            [dict(BASE, pc1=0.0 if pair % 2 else shift) for pair in range(24)],
            stay=lambda pair: bool(pair % 2),
        )
        found = {
            (c["component"], c["end"], c["task"]): c
            for c in A.compare(A.analyse(rows, words, "eligible"), words)
        }
        for task in "CK":
            c = found["pc1", "A", task]
            assert (c["treated"], c["controls"], c["matched"]) == (12, 12, 12)
            assert close(c["median"], shift) and close(c["low"], shift) and close(c["high"], shift)
            assert c["statement"] == statement
            assert found["pc1", "B", task]["matched"] == 0  # both groups differ from B

    def compared(kinds, values, ratios=None):
        """compare() on its own inputs: a word class at A and a function value per pair."""
        ratios = ratios or [0.5] * len(kinds)
        result = dict(
            tasks=["C"],
            kept={"C": ["C1", "C2"], "K": []},
            values={p: {f: dict(pc1=v, rest=v) for f in ("C1", "C2")} for p, v in enumerate(values)},
            units=[
                dict(pair=p, component=c, word={"A": (kind, False), "B": ("same", False)})
                for p, kind in enumerate(kinds)
                for c in A.CONTROL
            ],
        )
        words = {
            (64, p, "pc1"): dict(d_norm=1.0, ratio=ratio, js_ab=0.5, entropy_a=3.0, entropy_b=4.0)
            for p, ratio in enumerate(ratios)
        }
        return next(c for c in A.compare(result, words) if (c["component"], c["end"]) == ("pc1", "A"))

    # The caliper is one sample standard deviation (n - 1), and it is inclusive. Over the
    # ratios 0, 1 and -1 that deviation is exactly 1, so pairs 0 and 1 are exactly one apart.
    # With the population deviation, 0.816, they would be 1.22 apart and stay unmatched.
    c = compared(["different", "same", "close call"], [0.3, 0.1, 0.0], ratios=[0.0, 1.0, -1.0])
    assert (c["treated"], c["controls"], c["matched"]) == (1, 1, 1) and close(c["median"], 0.2)
    c = compared(["different", "same", "close call"], [0.3, 0.1, 0.0], ratios=[0.0, 1.0000001, -1.0])
    assert (c["treated"], c["controls"], c["matched"]) == (1, 1, 0) and "median" not in c
    # Ten matched pairs are judged, nine are not. The limits of +-0.15 are inside.
    for n, gap, statement in (
        (9, 0.0, "not judged: fewer than 10 matched pairs"),
        (10, 0.15, "interval inside +-0.15"),
        (10, -0.15, "interval inside +-0.15"),
        (10, math.nextafter(0.15, 1), "interval not inside +-0.15"),
        (10, math.nextafter(-0.15, -1), "interval not inside +-0.15"),
    ):
        c = compared(["different", "same"] * n, [gap, 0.0] * n)
        assert (c["matched"], c["median"], c["statement"]) == (n, gap, statement)
        assert (c["low"], c["high"]) == (gap, gap)
    # Unequal differences: the interval is the bootstrap of the differences of the matched
    # pairs, in ascending order of the treated pairs.
    c = compared(["different", "same"] * 12, [x for gap in (-0.3, -0.1, 0.0, 0.05, 0.1, 0.12, 0.2, 0.25, 0.3, 0.4, 0.6, 0.9) for x in (gap, 0.0)])
    assert (c["matched"], c["low"], c["high"]) == (12, *UNEVEN) and close(c["median"], 0.16)
    assert c["statement"] == "interval not inside +-0.15"


def copy_of(module, directory):
    """The module as loaded from its copy in a directory, like a script run there."""
    spec = importlib.util.spec_from_file_location(f"{module}_copy", Path(directory) / f"{module}.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def write(stage, name, rows, out="data"):
    with open(f"{out}/{stage}_{name}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def context(stage, rows, twist=None):
    """The context table: one row per pair-frame and run. twist may alter a written row."""
    out = []
    for r in rows:
        for run in RUNS:
            row = dict(stage=r["stage"], family=r["family"], sample=r["sample"], pair=r["pair"],
                       a=r["a"], b=r["b"], recipe=run, lo=r["lo_" + run], ratio_c=r["ratio_c"])
            out.append(twist(row) or row if twist else row)
    write(stage, "context", out)


def checks(stage, base=None, bad=(), lie=None, blank=None):
    """The frame checks. bad frames failed, lie failed but claims not to, blank lacks a value."""
    rows = []
    for f, family in enumerate(freeze.FAMILIES):
        for sample in range(freeze.SAMPLES[stage]):
            key, exact = (family, sample), family[0] == "K"
            failed = key in bad or key == lie
            row = dict(stage=stage, family=family, sample=sample,
                       seed=(base or freeze.FRAME_SEED[stage]) + 100 * f + sample)
            row["identity_max_abs"] = 2e-9 if failed and not exact else 0.0
            row["full_max_abs"] = "" if not exact or key == blank else 2e-9 if failed else 0.0
            row["valid"] = int(key not in bad)
            rows.append(row)
    write(stage, "checks", rows)


def meta(stage, name, **changes):
    """The metadata of one stage. A change to None leaves the field out."""
    content = dict(stage=stage, commit=COMMIT, dirty_files="0", python="3.12.14",
                   platform="Linux-made-up-x86_64", torch="2.12.1+cpu", pairs=freeze.PAIRS[stage])
    if name == "meta":
        content.update(machine="x86_64", threads=16, dtype="torch.float64", axis_explained=0.94,
                       frames=len(freeze.FAMILIES) * freeze.SAMPLES[stage], rng_matches_archive=True)
    else:
        content.update(threads=3, axis_explained_fp32=0.94, axis_explained_fp64=0.94)
    content.update(changes)
    Path(f"data/{stage}_{name}.json").write_text(
        json.dumps({k: v for k, v in content.items() if v is not None})
    )


def swaps(name, drop=0, **changes):
    """The solo stage's full-swap checks: one row per forward pass and precision."""
    rows = [
        dict(dict(stage=name, precision=p, batch=b, reverse_max_abs=1e-6 if p == 32 else 1e-14), **changes)
        for p in (32, 64)
        for b in range(math.ceil(freeze.PAIRS[name] / freeze.BATCH))
    ]
    write(name, "solo_checks", rows[: len(rows) - drop])


def refusals():
    """The analysis refuses tables that are not the registered panel: nothing is written
    and nothing is printed. On a panel of the size of the smoke stage."""
    stage = "smoke"
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        os.mkdir("data")
        table, words = [], {}
        for pair in range(8):
            table += frames(pair, BASE, stage=stage, samples=2)
            words.update(solo(pair, stage=stage))
        words = list(words.values())

        def inputs():
            m = json.loads(Path("data/smoke_meta.json").read_text())
            s = json.loads(Path("data/smoke_solo_meta.json").read_text())
            rows = gate.frames(stage, m)
            tokens = A.registered(stage, m, s, rows)
            A.solo_table(stage, tokens)
            freeze.solo_checks("data/smoke_solo_checks.csv", len(tokens), stage)
            return rows

        def refused(text):
            before, out = sorted(os.listdir("data")), io.StringIO()
            sys.argv = ["analyze.py", stage]
            with contextlib.redirect_stdout(out):
                ok = stops(A.main, text)
            return ok and out.getvalue() == "" and sorted(os.listdir("data")) == before

        def restore():
            context(stage, table)
            checks(stage)
            meta(stage, "meta")
            meta(stage, "solo_meta")
            write(stage, "solo", words)
            swaps(stage)

        restore()
        assert len(inputs()) == 8 * 16  # the panel itself passes every check of the inputs

        # The gate derives eligibility from the log-odds, and every limit is inside.
        limits = {"C1": ["limit", "narrow"], "K2": ["thin", "limit"]}
        edge = [r for pair in range(8) for r in frames(pair, BASE, limits, stage=stage, samples=2)]
        for r in edge:
            if r["family"] in OFF and r["sample"] == 1:  # LO_A exactly 1, or a sixteenth below
                r["lo_A"] = 1.0 if r["pair"] % 2 else 0.9375
                flags(r)
        context(stage, edge)
        got = {(r["family"], r["sample"], r["pair"]): r for r in inputs()}
        derived = ("sep", "mid", "s", "eligible", "both_ends", "usable")
        for r in edge:
            mine = got[r["family"], r["sample"], r["pair"]]
            assert all(mine.get(k) == r.get(k) for k in derived), (r, mine)
        count = lambda family, sample, k: sum(
            r[k] for (f, s, _), r in got.items() if (f, s) == (family, sample)
        )
        assert [count("C1", s, k) for s in (0, 1) for k in ("eligible", "both_ends")] == [8, 8, 0, 0]
        assert [count("K2", s, k) for s in (0, 1) for k in ("eligible", "both_ends")] == [0, 0, 8, 8]
        assert [count(f, s, "usable") for f in OFF for s in (0, 1)] == [8, 4, 8, 4]
        context(stage, table)

        # The frames and their checks.
        checks(stage, base=31000)
        assert refused("frames or their seeds")
        checks(stage, lie=("K1", 0))
        assert refused("a check and its validity flag disagree")
        checks(stage, blank=("K2", 1))
        assert refused("malformed or repeated check")
        checks(stage)
        # A frame that failed its checks is left out, and what it holds is not read.
        checks(stage, bad={("K1", 1), ("C2", 0)})
        lost = lambda r: (r["family"], r["sample"]) in {("K1", 1), ("C2", 0)}
        context(stage, table, lambda row: dict(row, lo="", ratio_c="not measured") if lost(row) else None)
        rows = inputs()
        assert sum(not r["valid"] for r in rows) == 16
        assert all((r["lo_A"], r["ratio_c"], r.get("eligible")) == (None, None, None) for r in rows if not r["valid"])
        assert all(r["valid"] == (not lost(r)) for r in rows)
        text = io.StringIO()
        with contextlib.redirect_stdout(text):
            reasons = gate.describe(stage, json.loads(Path("data/smoke_meta.json").read_text()), rows)[0]
        assert "frames 16  invalid 2 " in text.getvalue() and reasons[0].startswith("condition 2: 2 invalid")
        assert "excluded by condition 2: C2 sample 0  identity 2.00e-09  full n/a" in text.getvalue()
        assert "excluded by condition 2: K1 sample 1  identity 0.00e+00  full 2.00e-09" in text.getvalue()
        checks(stage)

        # The context table.
        context(stage, [dict(r, lo_pc1=float("nan")) if (r["pair"], r["family"]) == (3, "C1") else r for r in table])
        assert refused("not finite in a valid frame")
        late = lambda row: dict(row, ratio_c=0.123) if (row["pair"], row["family"], row["recipe"]) == (3, "C1", "donor") else None
        context(stage, table, late)
        assert refused("ratio_c differs between the runs")
        context(stage, [dict(r, a=r["b"], b=r["a"]) if (r["pair"], r["family"]) == (3, "C1") else r for r in table])
        assert refused("changes between frames")
        context(stage, table, lambda row: dict(row, a="7") if (row["pair"], row["family"], row["recipe"]) == (3, "C1", "rand") else None)
        assert refused("another stage or another pair")
        context(stage, [r for r in table if r["pair"] != 7])
        assert refused("incomplete panel")
        context(stage, table)

        # The metadata that the judgement and the report rest on.
        for name, change, text in (
            ("meta", dict(threads=3), "context stage, its pairs or its thread count"),
            ("meta", dict(dtype="torch.float32"), "context precision, frames or sampling"),
            ("meta", dict(rng_matches_archive=False), "context precision, frames or sampling"),
            ("meta", dict(axis_explained=None), "context axis"),
            ("meta", dict(torch=None), "context metadata"),
            ("solo_meta", dict(pairs=7), "solo stage, its pairs or its thread count"),
            ("solo_meta", dict(torch="2.12.0"), "the two stages ran in different environments"),
            ("solo_meta", dict(axis_explained_fp64=None), "solo axis"),
        ):
            meta(stage, name, **change)
            assert refused(text), text
            meta(stage, name)

        # The solo table.
        def one(**changes):
            """The solo table with pair 3's FP64 pc1 row changed."""
            hit = lambda r: (r["pair"], r["precision"], r["mode"]) == (3, 64, "pc1")
            write(stage, "solo", [dict(r, **changes) if hit(r) else r for r in words])

        for change, text in (
            (dict(js_a="nan"), "a solo value is not finite"),
            (dict(top=""), "a top token is not a token ID"),
            (dict(top="03"), "a top token is not a token ID"),
            (dict(top=str(freeze.VOCAB)), "a top token is not a token ID"),
            (dict(top="1"), "a top token and its margin disagree"),  # A's token, margin 1
            (dict(js_ab=0.4), "the two components report different endpoints"),
            (dict(js_a=0.75), "a solo value is outside its range"),
            (dict(margin_b=-0.5), "a solo value is outside its range"),
            (dict(a="5"), "the solo and context stages used different pairs"),
        ):
            one(**change)
            assert refused(text), text
        write(stage, "solo", [dict(r, d_norm=0.0) if r["pair"] == 3 else r for r in words])
        assert refused("a solo value is outside its range")
        write(stage, "solo", words[:-1])
        assert refused("incomplete solo panel")
        # Rounding at the ends of a physical range: up to 1e-6 in FP64 and 1e-4 in FP32.
        # Confirmation attempt 1 stopped on FP32 JS values 2.4e-6 above ln 2 (protocol v0.9).
        def both(precision, **changes):
            """The solo table with both components of pair 3 changed in one precision."""
            hit = lambda r: (r["pair"], r["precision"]) == (3, precision)
            write(stage, "solo", [dict(r, **changes) if hit(r) else r for r in words])

        both(32, js_ab=math.log(2) + 2.4e-6, js_b=math.log(2) + 2.4e-6)
        assert len(inputs()) == 8 * 16
        for precision, change in (
            (32, dict(js_ab=math.log(2) + 2e-4)),
            (32, dict(ratio=-2e-4)),
            (64, dict(js_ab=math.log(2) + 2e-6)),
        ):
            both(precision, **change)
            assert refused("a solo value is outside its range"), (precision, change)
        write(stage, "solo", words)
        for change, text in (
            (dict(drop=1), "missing or repeated"),
            (dict(stage="explore"), "not from this stage"),
            (dict(reverse_max_abs=-1.0), "non-negative"),
            (dict(reverse_max_abs=float("nan")), "non-negative"),
            (dict(reverse_max_abs=2e-9), "FP64 solo check failed"),
        ):
            swaps(stage, **change)
            assert refused(text), text
        swaps(stage)
        inputs()

    # A reanalysis reports which judgements it changes.
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        rows, words = panel([BASE] * 4)
        first = A.table([A.analyse(rows, words, rule) for rule in A.RULES])
        Path("first.csv").write_text(first, newline="")
        assert A.changes("first.csv", first) == ["rows whose judgement differs from the first analysis: 0 of 16"]
        rows, words = panel([dict(BASE, rest=0.4, donor=0.1)] + [BASE] * 3)
        again = A.table([A.analyse(rows, words, rule) for rule in A.RULES])
        assert A.changes("first.csv", again) == [
            "rows whose judgement differs from the first analysis: 2 of 16"
            "\n  function_B: 2\n  h2_B: 2\n  label_B_C: 2\n  label_B_K: 2"
        ]
        assert A.changes("none.csv", again)[0].startswith("the first analysis left no")


def guards():
    """freeze.py: the committed list, the solo checks, the history of attempts, and who may
    measure the confirmation inputs."""
    listed = freeze.manifest(HERE / "confirm_ids.csv")
    assert len(listed) == 512 and len({i for pair in listed for i in pair}) == 1024
    installed = ["one==1", "two==2"]
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        tmp = Path.cwd()  # as the system resolves it
        text = (HERE / "confirm_ids.csv").read_bytes()
        Path("confirm_ids.csv").write_bytes(text.replace(b"\n0,", b"\n1,", 1))
        assert stops(freeze.manifest, "not the committed list")
        Path("confirm_ids.csv").write_bytes(text)
        assert freeze.manifest() == listed

        os.mkdir("data")
        os.environ.pop("LRC00B_RERUN", None)
        swaps("confirm")
        test = lambda: freeze.solo_checks("data/confirm_solo_checks.csv", 512, "confirm")
        assert test() == {32: 1e-6, 64: 1e-14}  # FP32 is reported, not judged
        for change, text in (
            (dict(drop=1), "missing or repeated"),
            (dict(stage="explore"), "not from this stage"),
            (dict(reverse_max_abs=float("inf")), "non-negative"),
            (dict(reverse_max_abs=-1e-12), "non-negative"),
            (dict(reverse_max_abs=2e-9), "FP64 solo check failed"),
        ):
            swaps("confirm", **change)
            assert stops(test, text), text
        swaps("confirm")

        # The history of attempts: when another one may start.
        registry, attempts = tmp / "registry", tmp / "attempts"
        log = registry / "attempts.txt"
        os.makedirs(registry / "lock")
        os.makedirs(attempts / "attempt-1")
        os.makedirs(attempts / "attempt-2")
        line = lambda k, *fields: "\t".join(["2026-12-20T00:00:00Z", f"attempt {k}", *fields]) + "\n"
        start = lambda k: line(k, "started", f"commit {COMMIT}", f"directory {attempts}/attempt-{k}", "reason: x")
        reason = "the solo stage ended on a full disk"
        assert freeze.history(registry, "") == 1
        log.write_text(start(1) + line(1, "stage the solo stage") + line(1, "ended", "status 1 during the solo stage"))
        for short in ("", "  \t ", "again", "a b c d e f"):
            assert stops(lambda: freeze.history(registry, short), "already been started")
        assert freeze.history(registry, reason) == 2
        log.write_text(start(1))  # no end on record: the start was cut off
        assert freeze.history(registry, reason) == 2
        log.write_text(start(1) + line(1, "ended", "status 143 during the context stage") + start(2))
        assert freeze.history(registry, reason) == 3
        mark = attempts / "attempt-1" / "analysis.started"
        mark.write_text("analysis started\n")
        assert stops(lambda: freeze.history(registry, reason), "Attempt 1 reached the analysis")
        mark.unlink()
        log.write_text(start(1) + line(1, "analysis started") + line(1, "ended", "status 1 during the analysis"))
        assert stops(lambda: freeze.history(registry, reason), "Attempt 1 reached the analysis")
        log.write_text(start(1) + line(1, "ended", "status 0 during the analysis"))
        assert stops(lambda: freeze.history(registry, reason), "inconsistent")
        log.write_text(start(1).replace("attempt-1", "attempt-9"))
        assert stops(lambda: freeze.history(registry, reason), "is missing")
        for broken in (start(2), "no tabs here\n", line(1, "ended", "status 1 during x"), start(1) + start(1)):
            log.write_text(broken)
            assert stops(lambda: freeze.history(registry, reason), "The attempt history")

        # An attempt directory as run.sh leaves it before the solo stage.
        work = attempts / "attempt-1"
        for name in ("freeze.py", "confirm_ids.csv", "gate.py"):
            shutil.copy(HERE / name, work / name)
        os.chdir(work)
        F = copy_of("freeze", work)
        Path(F.REGISTERED).write_text("\n".join(installed) + "\n")
        F.record(1, COMMIT, registry)
        log.write_text(start(1))
        Path("accept.txt").write_text("rows 2048 vs 2048\nACCEPT yes\n")
        found = F.attempt()
        assert (found["attempt"], found["commit"], found["directory"]) == ("1", COMMIT, str(work))
        assert sorted(found["files"]) == ["confirm_ids.csv", "freeze.py", "gate.py", F.REGISTERED]
        assert F.intact(found) == F.live(found) == []
        env = dict(LRC00B_CONFIRM="frozen", LRC_COMMIT=COMMIT, LRC_DIRTY="0")
        saved = {k: os.environ.get(k) for k in env}

        def refused(step, threads, text, module=F, here=freeze.REFERENCE, packages=installed, **changes):
            """Is this start refused, for this reason, without claiming the step?"""
            os.environ.update(env)
            for key, value in changes.items():
                os.environ.pop(key) if value is None else os.environ.update({key: value})
            claims = sorted(Path.cwd().glob("claim.*"))
            call = lambda: module.authorize(step, "confirm", threads, here, packages)
            return stops(call, text) and sorted(Path.cwd().glob("claim.*")) == claims

        try:
            assert refused("solo", 3, "LRC00B_CONFIRM is not set", LRC00B_CONFIRM=None)
            assert refused("solo", 3, "no clean commit", LRC_DIRTY="2")
            assert refused("solo", 3, "no clean commit", LRC_COMMIT=None)
            assert refused("solo", 3, "for another commit", LRC_COMMIT="f" * 40)
            assert refused("solo", 16, "16 threads instead of 3")
            assert refused("solo", 3, "not the reference platform", here=("Darwin", "arm64", "3", "12"))
            assert refused("solo", 3, "not the registered environment", packages=installed + ["three==3"])
            # The code that runs must be the code that the attempt recorded.
            assert refused("solo", 3, "the running code is not the code in the attempt directory", module=freeze)
            Path("gate.py").write_text(Path("gate.py").read_text() + "\n")
            assert refused("solo", 3, "files differ from the attempt record: gate.py")
            shutil.copy(HERE / "gate.py", "gate.py")
            # The attempt must be the one that run.sh is running now.
            os.rmdir(registry / "lock")
            assert refused("solo", 3, "does not hold the registry lock")
            os.mkdir(registry / "lock")
            log.write_text(start(1) + start(2))
            assert refused("solo", 3, "does not list this attempt as the one in progress")
            log.write_text(start(1))
            Path("attempt.txt").rename("kept.txt")
            assert refused("solo", 3, "no attempt record from run.sh")
            Path("attempt.txt").write_text(Path("kept.txt").read_text().replace(str(work), str(work) + "-copy"))
            assert refused("solo", 3, "belongs to another directory")
            Path("kept.txt").replace("attempt.txt")
            # Acceptance comes first, and the solo stage before the context stage.
            Path("accept.txt").write_text("ACCEPT no: a nearest-distribution decision changed\n")
            assert refused("solo", 3, "the acceptance check has not passed")
            Path("accept.txt").write_text("rows 2048 vs 2048\nACCEPT yes\n")
            assert refused("context", 16, "the solo stage has not finished here")

            F.authorize("solo", "confirm", 3, freeze.REFERENCE, installed)
            assert Path("claim.solo").is_file()
            # A step that was started is not started again, whether or not it finished.
            assert refused("solo", 3, "the solo stage was already started in this attempt")
            assert refused("context", 16, "the solo stage has not finished here")
            os.mkdir("data")
            swaps("confirm", reverse_max_abs=2e-9)
            F.done("solo", "confirm")
            assert refused("context", 16, "FP64 solo check failed")
            swaps("confirm")
            assert refused("context", 3, "3 threads instead of 16")
            F.authorize("context", "confirm", 16, freeze.REFERENCE, installed)
            assert refused("context", 16, "the context stage was already started in this attempt")
            F.done("context", "confirm")
            assert sorted(p.name for p in Path.cwd().glob("*.*") if p.suffix in (".solo", ".context")) == [
                "claim.context", "claim.solo", "done.context", "done.solo"
            ]

            # The other stages need nothing and leave nothing.
            os.chdir(tmp)
            os.environ.pop("LRC00B_CONFIRM")
            freeze.authorize("solo", "explore", 3)
            freeze.done("solo", "explore")
            assert not list(tmp.glob("claim.*")) and not list(tmp.glob("done.*"))
            assert freeze.environment("missing.txt", freeze.REFERENCE, installed) == [
                "the installed packages are not the registered environment"
            ]
        finally:
            for key, value in saved.items():
                os.environ.pop(key, None)
                if value is not None:
                    os.environ[key] = value


def drill():
    """A whole confirmation analysis on made-up tables for the committed pairs.

    The numbers mean nothing. This checks that analyze.py accepts the registered panel in
    an attempt directory, analyses it once, and corrects an analysis only in a new place.
    """
    listed = freeze.manifest(HERE / "confirm_ids.csv")
    variants = [dict(BASE), dict(BASE, rest=0.4, donor=0.1), dict(BASE, pc1=0.5, flip=0.1, ratio_c=0.3)]
    quiet = {k: v for k, v in os.environ.items() if not k.startswith("LRC")}
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        os.makedirs("registry/lock")
        os.makedirs("work/data")
        registry = Path.cwd() / "registry"
        os.chdir("work")
        for name in ("analyze.py", "gate.py", "freeze.py", "confirm_ids.csv"):
            shutil.copy(HERE / name, name)
        F = copy_of("freeze", Path.cwd())
        Path(F.REGISTERED).write_text("numpy==9.9\ntorch==2.12.1+cpu\n")
        F.record(1, COMMIT, registry)

        table, words = [], {}
        for pair, (a, b) in enumerate(listed):
            ids = (str(a), str(b))
            table += frames(pair, variants[pair % 3], tokens=ids, stage="confirm")
            words.update(solo(pair, stay=pair % 4 == 0, tokens=ids, stage="confirm"))
        words = list(words.values())
        # One frame failed its full-exchange check. It is excluded, and the analysis goes on.
        lost = lambda r: (r["family"], r["sample"]) == ("K3", 7)
        context("confirm", table, lambda row: dict(row, lo="", ratio_c="") if lost(row) else None)
        checks("confirm", bad={("K3", 7)})
        meta("confirm", "meta")
        meta("confirm", "solo_meta")
        write("confirm", "solo", words)
        swaps("confirm")

        def analysis(**env):
            """Run analyze.py here as run.sh does. Returns its status, output and messages."""
            done = subprocess.run(
                [sys.executable, "-I", "analyze.py", "confirm"],
                capture_output=True, text=True, env=dict(quiet, **env),
            )
            return done.returncode, done.stdout, done.stderr

        def untouched():
            return sorted(p.name for p in Path("data").iterdir()) == [
                "confirm_checks.csv", "confirm_context.csv", "confirm_meta.json",
                "confirm_solo.csv", "confirm_solo_checks.csv", "confirm_solo_meta.json",
            ] and not Path("analysis.started").exists() and not list(Path.cwd().glob("reanalysis-*"))

        # The checks that only the confirmation stage has, on the panel as analyze.py reads it.
        m = json.loads(Path("data/confirm_meta.json").read_text())
        s = json.loads(Path("data/confirm_solo_meta.json").read_text())
        rows = gate.frames("confirm", m)
        tokens = A.registered("confirm", m, s, rows)
        assert tokens == {k: (str(a), str(b)) for k, (a, b) in enumerate(listed)}
        for change, text in (
            ((dict(m, dirty_files="1"), s), "one clean commit"),
            ((m, dict(s, commit="f" * 40)), "one clean commit"),
            ((dict(m, commit="f" * 40), dict(s, commit="f" * 40)), "not from the commit of this attempt"),
            ((dict(m, torch="2.0.0"), dict(s, torch="2.0.0")), "not measured in the registered environment"),
            ((dict(m, python="3.11.9"), dict(s, python="3.11.9")), "not measured in the registered environment"),
            ((dict(m, machine="arm64"), s), "not measured in the registered environment"),
        ):
            assert stops(lambda: A.registered("confirm", *change, rows), text), text
        other = [dict(r, a=r["b"], b=r["a"]) if r["pair"] == 9 else r for r in rows]
        assert stops(lambda: A.registered("confirm", m, s, other), "pairs differ from the committed list")
        assert untouched()

        # Before the context stage has finished, and before a first analysis, nothing starts.
        status, out, err = analysis()
        assert status and out == "" and "the context stage has not finished here" in err and untouched()
        F.done("context", "confirm")
        status, out, err = analysis(LRC00B_REANALYSIS="the first analysis miscounted the small moves")
        assert status and out == "" and "for tables that have been analysed before" in err and untouched()
        # Nor on code that is not the code of the attempt.
        Path("gate.py").write_text(Path("gate.py").read_text() + "\n")
        status, out, err = analysis()
        assert status and out == "" and "files differ from the attempt record: gate.py" in err and untouched()
        shutil.copy(HERE / "gate.py", "gate.py")

        # The first analysis.
        status, out, err = analysis()
        assert status == 0 and err == "", err
        assert out.startswith("LRC-00-B confirm analysis\ncommit ") and "rehearsal" not in out
        assert "frames 64  invalid 1 " in out and "excluded by condition 2: K3 sample 7" in out
        assert out.count("\nverdict: ") == 4 and "\nconclusions\n" in out
        mark = Path("analysis.started").read_text().splitlines()
        assert mark[0] == "analysis started" and mark[1] == "analyze.py " + freeze.digest("analyze.py")
        first = Path("data/confirm_transplants.csv").read_bytes()
        stored = list(csv.DictReader(first.decode().splitlines()))
        assert len(stored) == 2 * 512 * 2
        assert {(int(r["pair"]), (int(r["a"]), int(r["b"]))) for r in stored} == set(enumerate(listed))
        # A third of the pairs move the function with pc1 in a small step: at A their word
        # differs from A unless pc1 stays, the function differs, and the move is small.
        small = [r for r in stored if (r["rule"], r["component"], r["h1_A"]) == ("eligible", "pc1", "small move")]
        assert len(small) == sum(1 for pair in range(512) if pair % 3 == 2 and pair % 4)
        assert {r["frames_K3"] for r in stored if r["rule"] == "eligible"} == {"7"}
        frames_written = Path("data/confirm_frames.csv").read_bytes()

        # It is not repeated. A correction needs its reason and writes elsewhere.
        status, out, err = analysis()
        assert status and out == "" and "These tables have been analysed" in err
        status, out, err = analysis(LRC00B_REANALYSIS="  again ")
        assert status and out == "" and "needs the reason of the correction" in err
        assert not list(Path.cwd().glob("reanalysis-*"))
        for k in (1, 2):
            status, out, err = analysis(LRC00B_REANALYSIS="the report\tmiscounted\nthe small moves")
            assert status == 0 and err == "", err
            assert out.startswith(
                f"LRC-00-B confirm analysis\nreanalysis {k} of saved tables: nothing is measured again\n"
                "reason: the report miscounted the small moves\ncode sha256: analyze.py "
            )
            assert "rows whose judgement differs from the first analysis: 0 of 2048\n" in out
            assert f"pair-frame table: reanalysis-{k}/confirm_frames.csv" in out
            assert Path(f"reanalysis-{k}/confirm_transplants.csv").read_bytes() == first
            assert Path(f"reanalysis-{k}/confirm_frames.csv").read_bytes() == frames_written
            assert Path(f"reanalysis-{k}/reason.txt").read_text().splitlines()[1] == "reason: the report miscounted the small moves"
        assert Path("data/confirm_transplants.csv").read_bytes() == first
        assert Path("analysis.started").read_text().splitlines() == mark


if __name__ == "__main__":
    parts()
    whole()
    matched()
    refusals()
    guards()
    drill()
    print("LRC-00-B judgement checks passed")
