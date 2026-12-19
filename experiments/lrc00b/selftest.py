"""Checks of the LRC-00-B judgement code on constructed inputs. Standard library only.

No model and no measured data: every table here is written by hand so that the expected
labels, counts and verdicts follow from protocol.md alone.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze as A
from gate import MOVES, OFF

TARGET = A.TARGET
BASE = dict(pc1=0.0, flip=0.0, rest=1.0, donor=0.5, rand=0.0, ratio_c=0.8)


def frames(pair, design, short=False, no_k=False):
    """Pair-frame rows as gate.frames returns them, with chosen effects e per intervention."""
    rows = []
    for family in TARGET:
        for sample in range(8):
            a, b = 6.0, -6.0
            if (short and sample >= 4) or (no_k and family[0] == "K"):
                a, b = 0.5, -0.5  # separation 1: not eligible under either rule
            s = a - b
            row = dict(family=family, sample=sample, pair=pair, a=str(1000 + pair), b=str(2000 + pair))
            row.update(valid=1, lo_A=a, lo_B=b, lo_D=0.0, lo_full=b, ratio_c=design["ratio_c"])
            row.update({"lo_" + m: a - design[m] * s for m in MOVES})
            row.update(sep=s, mid=0.0, s=s, eligible=int(s >= 2), both_ends=int(a >= 1 and b <= -1))
            rows.append(row)
    for family in OFF:
        for sample in range(design.get("off_frames", 8)):
            row = dict(family=family, sample=sample, pair=pair, a=str(1000 + pair), b=str(2000 + pair))
            row.update(valid=1, lo_A=3.0, lo_B=3.0, lo_D=3.0, lo_full=3.0, usable=1, ratio_c=0.5)
            row.update({"lo_" + m: 3.0 + design.get("off", 0.1) for m in MOVES})
            row.update(sep=0.0, mid=3.0, s=0.0)
            rows.append(row)
    return rows


def solo(pair, flicker=False, stay=False):
    """Solo rows: pc1 lands on a third token, rest lands on B's token and near B.

    With stay, pc1 keeps A's token instead.
    """
    table = {}
    for precision in (32, 64):
        shared = dict(a=str(1000 + pair), b=str(2000 + pair), top_a="1", top_b="2", js_ab=0.5)
        shared.update(d_norm=10.0 + pair, ratio=0.5 + pair / 1000, entropy_a=3 + pair / 100, entropy_b=4 - pair / 100)
        third = "2" if flicker and precision == 32 else "1" if stay else "3"
        table[precision, pair, "pc1"] = dict(shared, top=third, margin_a=1.0, margin_b=1.0, js_a=0.2, js_b=0.3)
        table[precision, pair, "rest"] = dict(shared, top="2", margin_a=2.0, margin_b=0.0, js_a=0.5, js_b=0.01)
    return table


def close(x, y):
    return abs(x - y) < 5e-5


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
    weak = dict(rows[64, 0, "pc1"], margin_a=0.09)
    assert A.word("A", rows[32, 0, "pc1"], weak)[0] == "close call"
    rows = solo(0, flicker=True)  # FP32 and FP64 disagree about the moved point
    assert A.word("B", rows[32, 0, "pc1"], rows[64, 0, "pc1"])[0] == "close call"
    assert A.word("A", rows[32, 0, "pc1"], rows[64, 0, "pc1"])[0] == "different"

    lo, hi = A.clopper_pearson(0, 20)
    assert lo == 0 and close(hi, 1 - 0.025 ** (1 / 20))
    lo, hi = A.clopper_pearson(10, 20)
    assert close(lo, 0.27196) and close(hi, 0.72804)
    lo, hi = A.clopper_pearson(20, 20)
    assert close(lo, 0.025 ** (1 / 20)) and hi == 1
    assert A.clopper_pearson(0, 0) == (0.0, 1.0)

    z = {1: [0, 0], 2: [0.5, 0], 3: [0.4, 0], 4: [0.4, 0], 5: [3, 3], 6: [0.9, 0.9]}
    assert A.match([1, 2], [3, 4, 5], z) == [(1, 3), (2, 4)]  # ties go to the smaller pair
    assert A.match([1], [5], z) == []  # outside the caliper
    assert A.match([2, 1], [6], z) == [(1, 6)]  # ascending order of the treated pairs
    values = [0.1 * i for i in range(12)]
    assert A.bootstrap(values) == A.bootstrap(values) and A.bootstrap([0.5] * 10) == (0.5, 0.5)
    low, high = A.bootstrap(values)
    assert min(values) <= low <= high <= max(values)

    v = A.verdict
    assert v(["x"], 100, 50) == "withheld: x" and v([], 19, 19).startswith("withheld: 19")
    assert v([], 20, 10) == "observed" and v([], 30, 9).startswith("not observed")


def whole():
    designs = (
        [dict(BASE)] * 30  # pc1 leaves the function at A, rest carries it to B
        + [dict(BASE, rest=0.4, donor=0.1)] * 5  # rest stops short of B
        + [dict(BASE, short=True)] * 3  # four eligible frames per family
        + [dict(BASE, off=8.0)] * 2  # off-target contexts move as much as the targets
        + [dict(BASE, off_frames=3)] * 2  # six usable off-target frames
        + [dict(BASE, flicker=True)] * 2  # FP32 and FP64 disagree on the moved point
        + [dict(BASE, pc1=0.25)] * 2  # between the bands at A
        + [dict(BASE, rest=1.0, donor=0.9)] * 2  # rest is not apart from its control
    )
    rows, words = [], {}
    for pair, d in enumerate(designs):
        rows += frames(pair, d, short=d.get("short", False))
        words.update(solo(pair, flicker=d.get("flicker", False)))
    for rule in A.RULES:
        r = A.analyse(rows, words, rule)
        assert r["tasks"] == ["C", "K"] and not r["withheld"]
        # rest has an "A differ" or "B agree" label in every pair but the 3 short ones and
        # the 2 whose control follows it: 43. The off-target check removes 2 + 2 of them.
        assert r["specific"] == {"pc1": (0, 0), "rest": (4, 43)}
        got = {
            (name, component, end): sorted(
                (tag, n)
                for tag, n in A.Counter(
                    u[name][end] for u in r["units"] if u["component"] == component
                ).items()
                if tag
            )
            for name in ("h1", "h2")
            for component in A.CONTROL
            for end in A.ENDS
        }
        # pc1 lands on a third token: a word that differs from both endpoints.
        assert got["h1", "pc1", "A"] == [("case", 43), ("function undecided", 5)]
        assert got["h1", "pc1", "B"] == [
            ("candidate", 43), ("function undecided", 3), ("word close call", 2)
        ]
        # rest lands on B's token. Against A it is a different word, but a small move here.
        assert got["h1", "rest", "A"] == [("function undecided", 9), ("small move", 39)]
        assert got["h1", "rest", "B"] == []
        # Undecided: 3 short, 2 + 2 non-specific, 2 not apart from the control.
        assert got["h2", "rest", "B"] == [
            ("candidate", 34), ("case", 5), ("function undecided", 9)
        ]
        assert got["h2", "pc1", "B"] == [("word close call", 2)]
        assert got["h2", "pc1", "A"] == got["h2", "rest", "A"] == []
        assert r["verdict"]["h1"] == "observed"
        assert r["verdict"]["h2"].startswith("not observed; 95% upper bound on the proportion 0.2")
        A.compare(r, words)

    # The recall families fail condition 1: the copy task alone carries the judgement.
    rows, words = [], {}
    for pair in range(24):
        rows += frames(pair, BASE, no_k=True)
        words.update(solo(pair))
    r = A.analyse(rows, words, "eligible")
    assert r["tasks"] == ["C"] and r["kept"]["K"] == []
    assert {u["function"]["A"] for u in r["units"] if u["component"] == "pc1"} == {
        ("agree", "single task")
    }
    assert r["verdict"]["h1"] == "observed"

    # Matched comparison: pc1 changes the top token in the even pairs and keeps it in the odd
    # ones. Neighbouring pairs lie inside the calipers, and each changed pair has its effect
    # shifted by the same amount.
    for shift, statement in [(0.1, "a change of top token does not"), (0.5, "interval not inside")]:
        rows, words = [], {}
        for pair in range(24):
            rows += frames(pair, dict(BASE, pc1=0.0 if pair % 2 else shift))
            words.update(solo(pair, stay=bool(pair % 2)))
        found = {
            (c["component"], c["end"], c["task"]): c
            for c in A.compare(A.analyse(rows, words, "eligible"), words)
        }
        for task in "CK":
            c = found["pc1", "A", task]
            assert (c["treated"], c["controls"], c["matched"]) == (12, 12, 12)
            assert close(c["median"], shift) and close(c["low"], shift) and close(c["high"], shift)
            assert c["statement"].startswith(statement)
            assert found["pc1", "B", task]["matched"] == 0  # both groups differ from B

    # No task left: both hypotheses are withheld.
    rows, words = [], {}
    for pair in range(24):
        rows += frames(pair, BASE, no_k=True)
        words.update(solo(pair))
    rows = [dict(row, eligible=0, both_ends=0) if "eligible" in row else row for row in rows]
    r = A.analyse(rows, words, "eligible")
    assert r["tasks"] == [] and all(v.startswith("withheld") for v in r["verdict"].values())


if __name__ == "__main__":
    parts()
    whole()
    print("LRC-00-B judgement checks passed")
