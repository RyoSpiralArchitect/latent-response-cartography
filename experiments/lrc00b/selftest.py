"""Checks of the LRC-00-B judgement code on constructed inputs. Standard library only.

No model and no measured data. Every table here is written by hand, with eligibility
derived from the constructed log-odds by the rules of protocol.md, so that the expected
labels, counts and verdicts follow from the protocol alone. The last check drives the
whole confirmation analysis on made-up tables for the committed confirmation pairs.
"""

import contextlib
import csv
import io
import json
import os
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze as A
import freeze
from gate import MOVES, OFF

TARGET = A.TARGET
BASE = dict(pc1=0.0, flip=0.0, rest=1.0, donor=0.5, rand=0.0, ratio_c=0.8)
# One frame: LO_A, LO_B, and LO_A - LO_full as a share of LO_A - LO_B.
SHAPES = {
    "ends": (6.0, -6.0, 1.0),  # both rules: each side wins by 6 nats
    "diff": (6.0, 3.0, 1.0),  # the responses differ by 3 nats, but B never wins
    "none": (0.5, -0.5, 1.0),  # the responses differ by 1 nat: not eligible
    "weak": (6.0, -6.0, 0.2),  # eligible, but a fifth of the difference passes the slot
    "leak": (6.0, 3.5, 0.04),  # separated by 2.5 nats with S = 0.1: not eligible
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


def frames(pair, design, shape=None, tokens=None, stage="explore"):
    """Pair-frame rows as gate.frames returns them, with chosen effects e per intervention.

    shape maps a family to the kind of each of its eight frames. usable is the number of
    off-target frames whose A run prefers the right answer by at least 1 nat.
    """
    a_id, b_id = tokens or (str(1000 + pair), str(2000 + pair))
    rows = []
    for family in TARGET:
        kinds = (shape or {}).get(family, ["ends"] * 8)
        for sample, kind in enumerate(kinds):
            a, b, through = SHAPES[kind]
            s = through * (a - b)
            row = dict(stage=stage, family=family, sample=sample, pair=pair, a=a_id, b=b_id)
            row.update(valid=1, lo_A=a, lo_B=b, lo_D=0.0, lo_full=a - s, ratio_c=design["ratio_c"])
            row.update({"lo_" + m: a - design[m] * s for m in MOVES})
            rows.append(flags(row))
    for k in range(16):
        base = 3.0 if k < design.get("usable", 16) else 0.5
        row = dict(stage=stage, family=OFF[k % 2], sample=k // 2, pair=pair, a=a_id, b=b_id)
        row.update(valid=1, lo_A=base, lo_B=base, lo_D=base, lo_full=base, ratio_c=0.5)
        row.update({"lo_" + m: base + design.get("off", 0.1) for m in MOVES})
        rows.append(flags(row))
    return rows


def solo(pair, flicker=False, stay=False, tokens=None, stage="explore"):
    """Solo rows: pc1 lands on a third token, rest lands on B's token and near B.

    With stay, pc1 keeps A's token instead. With flicker, FP32 and FP64 disagree on pc1.
    """
    a_id, b_id = tokens or (str(1000 + pair), str(2000 + pair))
    table = {}
    for precision in (32, 64):
        shared = dict(stage=stage, precision=precision, pair=pair, a=a_id, b=b_id)
        shared.update(top_a="1", top_b="2", js_ab=0.5, d_norm=10.0 + pair % 50)
        shared.update(ratio=0.5 + pair % 50 / 1000, entropy_a=3 + pair % 50 / 100, entropy_b=4 - pair % 50 / 100)
        third = "2" if flicker and precision == 32 else "1" if stay else "3"
        near_a = 0.01 if stay else 0.2
        table[precision, pair, "pc1"] = dict(shared, mode="pc1", top=third, margin_a=0.0 if stay else 1.0, margin_b=1.0, js_a=near_a, js_b=0.3)
        table[precision, pair, "rest"] = dict(shared, mode="rest", top="2", margin_a=2.0, margin_b=0.0, js_a=0.5, js_b=0.01)
    return table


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

    z = {1: [0, 0], 2: [0.5, 0], 3: [0.4, 0], 4: [0.4, 0], 5: [3, 3], 6: [0.9, 0.9]}
    assert A.match([1, 2], [3, 4, 5], z) == [(1, 3), (2, 4)]  # ties go to the smaller pair
    assert A.match([1], [5], z) == []  # outside the caliper
    assert A.match([2, 1], [6], z) == [(1, 6)]  # ascending order of the treated pairs

    # The bootstrap as the protocol words it, written out again: random.Random(99000),
    # randrange for each index, 10,000 medians, the 501st and the 9,500th in ascending order.
    for values in (list(range(12)), [0.3, -1.0, 2.5, 0.0, 0.7, 0.2, 1.1], [0.5] * 10):
        rng = random.Random(99000)
        medians = sorted(
            median(values[rng.randrange(len(values))] for _ in values) for _ in range(10000)
        )
        assert A.bootstrap(values) == (medians[500], medians[9499])
        assert medians[499] <= medians[500] <= medians[9499] <= medians[9500]
    assert A.bootstrap(list(range(12))) == (3.0, 8.0)  # also computed outside this code
    assert A.bootstrap([0.5] * 10) == (0.5, 0.5)

    v = A.verdict
    assert v(["x"], 100, 50) == "withheld: x" and v([], 19, 19).startswith("withheld: 19")
    assert v([], 20, 10) == "observed" and v([], 30, 9).startswith("not observed")
    assert v([], 20, 10, ["K"]) == "observed (single task: K)"
    assert v([], 30, 9, ["C"]).endswith("(single task: C)")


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
    rows, words = [], {}
    for pair, d in enumerate(designs):
        rows += frames(pair, d, short if d.get("short") else None)
        words.update(solo(pair, flicker=d.get("flicker", False)))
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
        big = Counter((u["component"], u["big"]) for u in r["units"])
        assert big == {("pc1", True): 46, ("rest", False): 46, ("pc1", None): 3, ("rest", None): 3}

    # The two rules part: in the recall families the responses differ by 3 nats, but the B
    # run never prefers its own answer. The difference rule judges both tasks. Under the
    # both-ends rule no recall frame is eligible, and the copy task alone is judged.
    rows, words = [], {}
    for pair in range(24):
        rows += frames(pair, BASE, {family: ["diff"] * 8 for family in TARGET[3:]})
        words.update(solo(pair))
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

    # One recall family survives, so the recall task is withheld. That family is still a
    # valid family of each transplant: its frames stay in the pools of conditions 4 and 5.
    lone = {"K2": ["none"] * 8, "K3": ["none"] * 8}
    rows = [row for pair in range(24) for row in frames(pair, BASE, lone)]
    r = A.analyse(rows, words, "eligible")
    assert r["tasks"] == ["C"] and r["kept"]["K"] == ["K1"]
    assert all(sorted(v) == ["C1", "C2", "C3", "K1"] for v in r["values"].values())
    assert {u["frames"] for u in r["units"]} == {32}
    assert all(set(u["label"]) == {("A", "C"), ("B", "C")} for u in r["units"])

    # Mediation. C3 passes a fifth of the response difference through the slot: condition 3
    # removes it under either rule. In C2 half of the frames are separated without passing
    # anything through the slot. They count for the difference rule's ratio only.
    mixed = {"C2": ["ends"] * 4 + ["leak"] * 4, "C3": ["weak"] * 8}
    rows = [row for pair in range(24) for row in frames(pair, BASE, mixed)]
    for rule, ratio in (("eligible", 0.52), ("both_ends", 1.0)):
        r = A.analyse(rows, words, rule)
        families = {f["family"]: f for f in r["families"]}
        assert close(families["C2"]["mu"], ratio) and families["C2"]["eligible"] == 96
        assert close(families["C3"]["mu"], 0.2) and families["C3"]["note"].strip() == "<- condition 3"
        assert r["kept"]["C"] == ["C1", "C2"] and r["tasks"] == ["C", "K"]

    # Matched comparison: pc1 changes the top token in the even pairs and keeps it in the odd
    # ones. Neighbouring pairs lie inside the calipers, and each changed pair has its effect
    # shifted by the same amount.
    for shift, statement in [(0.1, "interval inside +-0.15"), (0.5, "interval not inside +-0.15")]:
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
            assert c["statement"] == statement
            assert found["pc1", "B", task]["matched"] == 0  # both groups differ from B

    # No response separates anywhere: no family survives and both hypotheses are withheld.
    rows, words = [], {}
    for pair in range(24):
        rows += frames(pair, BASE, {family: ["none"] * 8 for family in TARGET})
        words.update(solo(pair))
    for rule in A.RULES:
        r = A.analyse(rows, words, rule)
        assert r["tasks"] == [] and not any(r["kept"].values())
        assert all(v.startswith("withheld: no task") for v in r["verdict"].values())


def guards():
    """freeze.py: the committed list, the solo checks, and who may start the confirmation."""
    listed = freeze.manifest(HERE / "confirm_ids.csv")
    assert len(listed) == 512 and len({i for pair in listed for i in pair}) == 1024
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        text = (HERE / "confirm_ids.csv").read_bytes()
        Path("confirm_ids.csv").write_bytes(text.replace(b"\n0,", b"\n1,", 1))
        assert stops(freeze.manifest, "not the committed list")
        Path("confirm_ids.csv").write_bytes(text)
        assert freeze.manifest() == listed

        def checks(rows):
            with open("checks.csv", "w", newline="") as f:
                w = csv.DictWriter(f, ["precision", "batch", "reverse_max_abs"])
                w.writeheader()
                w.writerows(dict(precision=p, batch=b, reverse_max_abs=x) for p, b, x in rows)
            return lambda: freeze.solo_checks("checks.csv", 512)

        good = [(p, b, 1e-6 if p == 32 else 1e-14) for p in (32, 64) for b in range(16)]
        assert checks(good)() == {32: 1e-6, 64: 1e-14}  # FP32 is reported, not judged
        assert stops(checks(good[:-1]), "missing or repeated")
        assert stops(checks(good + good[-1:]), "missing or repeated")
        assert stops(checks(good[:-1] + [(64, 15, float("nan"))]), "not finite")
        assert stops(checks(good[:-1] + [(64, 15, 2e-9)]), "FP64 solo check failed")

        os.mkdir("data")
        commit = "0123456789abcdef0123456789abcdef01234567"
        Path("attempt.txt").write_text(f"attempt 1\ncommit {commit}\n")
        env = dict(LRC00B_CONFIRM="frozen", LRC_COMMIT=commit, LRC_DIRTY="0")
        saved = {k: os.environ.get(k) for k in env}

        def refused(step, threads, here=freeze.REFERENCE, **changes):
            os.environ.update(env)
            for key, value in changes.items():
                if value is None:
                    os.environ.pop(key)
                else:
                    os.environ[key] = value
            return stops(lambda: freeze.authorize(step, "confirm", threads, here), "after the freeze")

        try:
            assert not refused("solo", 3)
            assert refused("solo", 3, LRC00B_CONFIRM=None) and refused("solo", 3, LRC_DIRTY="2")
            assert refused("solo", 3, LRC_COMMIT=None) and refused("solo", 3, LRC_COMMIT="f" * 40)
            assert refused("solo", 16) and refused("solo", 3, here=("Darwin", "arm64", "3", "12"))
            assert refused("context", 16)  # the solo stage has not run here
            checks(good)
            os.rename("checks.csv", "data/confirm_solo_checks.csv")
            assert refused("solo", 3)  # the solo stage already has output here
            assert not refused("context", 16) and refused("context", 3)
            Path("data/confirm_context.csv").write_text("")
            assert refused("context", 16)  # so has the context stage
            os.remove("data/confirm_context.csv")
            checks(good[:-1] + [(64, 15, 2e-9)])
            os.replace("checks.csv", "data/confirm_solo_checks.csv")
            assert stops(lambda: freeze.authorize("context", "confirm", 16, freeze.REFERENCE), "FP64")
            os.environ.pop("LRC00B_CONFIRM")
            freeze.authorize("solo", "explore", 3)  # the other stages need nothing
        finally:
            for key, value in saved.items():
                os.environ.pop(key, None)
                if value is not None:
                    os.environ[key] = value


def drill():
    """The whole confirmation analysis on made-up tables for the committed pairs.

    The numbers mean nothing. This checks that analyze.py accepts the registered panel,
    judges it without stopping, and refuses panels that are not the registered one.
    """
    listed = freeze.manifest(HERE / "confirm_ids.csv")
    commit = "0123456789abcdef0123456789abcdef01234567"
    variants = [dict(BASE), dict(BASE, rest=0.4, donor=0.1), dict(BASE, pc1=0.5, flip=0.1, ratio_c=0.3)]
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        os.mkdir("data")
        Path("confirm_ids.csv").write_bytes((HERE / "confirm_ids.csv").read_bytes())
        table, words = [], {}
        for pair, (a, b) in enumerate(listed):
            ids = (str(a), str(b))
            table += frames(pair, variants[pair % 3], tokens=ids, stage="confirm")
            words.update(solo(pair, stay=pair % 4 == 0, tokens=ids, stage="confirm"))

        def write(name, rows):
            with open(f"data/confirm_{name}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, list(rows[0]))
                w.writeheader()
                w.writerows(rows)

        def context(rows):
            write(
                "context",
                [
                    dict(stage=r["stage"], family=r["family"], sample=r["sample"], pair=r["pair"],
                         a=r["a"], b=r["b"], recipe=run, lo=r["lo_" + run], ratio_c=r["ratio_c"])
                    for r in rows
                    for run in ["A", "B", "D", "full"] + MOVES
                ],
            )

        def checks(stage="confirm", base=62000):
            write(
                "checks",
                [
                    dict(stage=stage, family=family, sample=sample, seed=base + 100 * f + sample,
                         identity_max_abs=0.0, full_max_abs=0.0 if family[0] == "K" else "", valid=1)
                    for f, family in enumerate(freeze.FAMILIES)
                    for sample in range(8)
                ],
            )

        def meta(name, **changes):
            content = dict(stage="confirm", commit=commit, dirty_files="0", python="3.12", torch="x",
                           threads=16 if name == "meta" else 3, pairs=512, frames=64, axis_explained=0.94,
                           axis_explained_fp32=0.94, axis_explained_fp64=0.94, rng_matches_archive=True)
            Path(f"data/confirm_{name}.json").write_text(json.dumps(dict(content, **changes)))

        def run():
            out = io.StringIO()
            sys.argv = ["analyze.py", "confirm"]
            with contextlib.redirect_stdout(out):
                A.main()
            return out.getvalue()

        context(table)
        checks()
        meta("meta")
        meta("solo_meta")
        write("solo", list(words.values()))
        write("solo_checks", [dict(precision=p, batch=b, reverse_max_abs=0.0) for p in (32, 64) for b in range(16)])
        text = run()
        assert text.startswith("LRC-00-B confirm analysis\n") and "rehearsal" not in text
        assert text.count("\nverdict: ") == 4 and "\nconclusions\n" in text
        with open("data/confirm_transplants.csv", newline="") as f:
            stored = list(csv.DictReader(f))
        assert len(stored) == 2 * 512 * 2
        assert {(int(r["pair"]), (int(r["a"]), int(r["b"]))) for r in stored} == set(enumerate(listed))
        # A third of the pairs move the function with pc1 in a small step: at A their word
        # differs from A unless pc1 stays, the function differs, and the move is small.
        small = [r for r in stored if (r["rule"], r["component"], r["h1_A"]) == ("eligible", "pc1", "small move")]
        assert len(small) == sum(1 for pair in range(512) if pair % 3 == 2 and pair % 4)

        # Panels that are not the registered one end before anything is printed.
        checks(base=31000)
        assert stops(run, "frames or their seeds")
        checks()
        meta("meta", dirty_files="1")
        assert stops(run, "one clean commit")
        meta("meta", threads=3)
        assert stops(run, "thread count")
        meta("meta")
        meta("solo_meta", commit="f" * 40)
        assert stops(run, "one clean commit")
        meta("solo_meta")
        context([dict(r, lo_pc1=float("nan")) if r["pair"] == 9 and r["family"] == "C1" else r for r in table])
        assert stops(run, "not finite in a valid frame")
        swapped = [dict(r, a=r["b"], b=r["a"]) if r["pair"] == 9 and r["family"] == "C1" else r for r in table]
        context(swapped)
        assert stops(run, "changes between frames")
        context([dict(r, a=r["b"], b=r["a"]) if r["pair"] == 9 else r for r in table])
        assert stops(run, "pairs differ from the committed list")
        context([r for r in table if r["pair"] != 511])
        assert stops(run)  # an incomplete panel
        context(table)
        write("solo", [dict(r, js_a="nan") if r["pair"] == 3 else r for r in words.values()])
        assert stops(run, "a solo value is not finite")
        write("solo", list(words.values()))
        write("solo_checks", [dict(precision=p, batch=b, reverse_max_abs=0.0) for p in (32, 64) for b in range(15)])
        assert stops(run, "missing or repeated")


if __name__ == "__main__":
    parts()
    whole()
    guards()
    drill()
    print("LRC-00-B judgement checks passed")
