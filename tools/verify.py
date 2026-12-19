"""Recompute the LRC-00 claims and the LRC-00-B gate figures from the archived CSVs.

No model or packages.
"""

import csv
import hashlib
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "lrc00"
FOLLOW = ROOT.parent / "lrc00b"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def data(name, size):
    with (ROOT / "data" / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == size, f"row count: {name}")
    return rows


def check_archive(root=ROOT, count=27):
    names = set()
    for line in (root / "evidence.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(name not in names, name)
        names.add(name)
        require(
            hashlib.sha256((root / name).read_bytes()).hexdigest() == digest,
            f"evidence changed: {name}",
        )
    require(len(names) == count, f"evidence inventory: {root.name}")
    print(f"Checked {len(names)} files in {root.name}")


def geometry():
    expected = {
        0: (46.289, 47.300),
        1000: (39.667, 45.039),
        8000: (1.965, 47.836),
        32000: (1.098, 45.137),
        143000: (1.126, 44.356),
    }
    for step, target in expected.items():
        obs = data(f"{step}_paired", 5696)
        require(
            len({(r["family"], r["condition"], r["r"], r["i"]) for r in obs})
            == len(obs),
            f"paired sample keys {step}",
        )
        checks = data(f"{step}_checks", 13)
        require(
            all(float(r["masked_max_abs"]) < 0.002 for r in checks), "masked controls"
        )
        layer = data(f"{step}_layers", 534)
        pr = {
            r["condition"]: float(r["centered_pr"])
            for r in layer
            if r["family"] == "iso" and r["r"] == "1" and r["layer"] == "3"
        }
        got = tuple(round(pr[c], 3) for c in ("solo", "bos"))
        require(got == target, f"PR at step {step}: {got}")
        print(f"step {step:6}  PR solo / BOS   {got}")
    prefixes = data("prefix", 1752)
    for cond, gap, count, value in [
        ("solo", "", 4, 1.13),
        ("bos", "1", 4, 43.91),
        ("bos", "0", 4, 43.84),
        ("token", "1", 128, 1.06),
    ]:
        vals = [
            float(r["centered_pr"])
            for r in prefixes
            if (r["layer"], r["cond"], r["gap"]) == ("3", cond, gap)
        ]
        require(
            len(vals) == count and round(median(vals), 2) == value,
            f"prefix {cond} {gap}",
        )
    outlier = [
        float(r["centered_pr"])
        for r in prefixes
        if (r["layer"], r["token"], r["gap"]) == ("3", "13", "1")
    ]
    print(f"ID 13 across four batches   {min(outlier):.3f} .. {max(outlier):.3f}")
    pc = data("pc_test", 3072)
    require(
        all(
            round(float(r["train_fraction"]) * 100, 2) == 94.23
            for r in pc
            if r["layer"] == "3"
        ),
        "layer 3 PC1 explained variance",
    )
    require(
        all(float(r["js"]) < 1e-8 for r in pc if r["mode"] == "identity"),
        "identity patch",
    )
    return {r["token"] for r in obs + pc if r["token"]}


def exchange(used):
    def endpoint(name, size):
        rows = data(name, size)
        result = {
            (r["condition"], r["mode"], r["pair"]): r
            for r in rows
            if float(r["t"]) == 1
        }
        require(len(result) == 1024, "incomplete endpoint panel")
        return result

    fp32 = endpoint("swap", 9216)
    fp64 = endpoint("double", 2048)

    def near_a(r):
        return float(r["js_a"]) < float(r["js_b"])

    top_changes = 0
    for key, r in fp64.items():
        low = fp32[key]
        require(
            (r["a"], r["b"]) == (low["a"], low["b"]),
            "different pairs across precisions",
        )
        require(
            near_a(r) == near_a(low) == (key[1] == "pc1"), f"nearest endpoint {key}"
        )
        require(float(r["js_a"]) != float(r["js_b"]), "tied distances")
        top_changes += r["top"] != low["top"]
    require(top_changes == 1, "FP32 vs FP64 top-1")
    for mode, expected in [
        ("pc1", (0.01177, 0.40358, 211, 171, 4, 41)),
        ("rest", (0.41319, 0.00962, 34, 1, 173, 42)),
    ]:
        panel = [fp64["solo", mode, str(i)] for i in range(256)]
        ids = {r[k] for r in panel for k in ("a", "b")}
        require(len(ids) == 512 and not (ids & used), "held-out token overlap")
        diff = [r for r in panel if r["top_a"] != r["top_b"]]
        counts = [sum(r["top"] == r[k] for r in diff) for k in ("top_a", "top_b")]
        summary = (
            round(median(float(r["js_a"]) for r in panel), 5),
            round(median(float(r["js_b"]) for r in panel), 5),
            sum(r["top"] == r["top_a"] for r in panel),
            *counts,
            len(diff) - sum(counts),
        )
        require(summary == expected, f"{mode}: {summary}")
        require(
            sum(float(r["ratio"]) > 0.5 for r in panel) == 163, "geometric reversals"
        )
        require(
            round(median(float(r["ratio"]) for r in panel) * 100, 2) == 67.79,
            "distance share",
        )
        print(f"{mode:4}  JS to A/B, kept A, distinct-top pairs A/B/other  {summary}")
    print("FP32 vs FP64: 0 nearest-distribution changes, 1 top-1 change")


def frames(run):
    """On-target rows of an LRC-00-B pair-frame table, with both eligibility rules recomputed."""
    path = FOLLOW / "data" / run / "explore_frames.csv"
    with path.open(newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["family"][0] in "CK"]
    require(
        len(rows) == 6 * 8 * 256
        and len({(r["family"], r["sample"], r["pair"]) for r in rows}) == len(rows)
        and all(r["valid"] == "1" for r in rows),
        f"pair-frame keys: {run}",
    )
    for r in rows:
        a, b, full = (float(r[k]) for k in ("lo_A", "lo_B", "lo_full"))
        r["sep"], r["mid"], r["s"] = a - b, (a + b) / 2, a - full
        r["ends"] = a >= 1 and b <= -1 and r["s"] >= 1
        r["diff"] = r["sep"] >= 2 and r["s"] >= 1
        require(
            (r["both_ends"], r["eligible"]) == (str(int(r["ends"])), str(int(r["diff"]))),
            f"stored eligibility: {run}",
        )
    return rows


def share(rows, key):
    return round(sum(r[key] for r in rows) / len(rows), 3)


def stopped_gate():
    """The exploration run that stopped at the gate, and the rule protocol v0.4 put in its place."""
    rows = frames("explore_v03")
    expected = {  # both-ends rule, difference rule, median separation
        "C1": (0.565, 0.887, 9.17),
        "C2": (0.447, 0.638, 6.99),
        "C3": (0.468, 0.707, 8.76),
        "K1": (0.272, 0.651, 3.72),
        "K2": (0.363, 0.749, 5.44),
        "K3": (0.433, 0.745, 6.76),
    }
    short = {"ends": 0, "diff": 0}
    centres = []
    for family, target in expected.items():
        panel = [r for r in rows if r["family"] == family]
        got = (
            share(panel, "ends"),
            share(panel, "diff"),
            round(median(r["sep"] for r in panel), 2),
        )
        require(got == target, f"LRC-00-B eligibility {family}: {got}")
        for sample in range(8):
            frame = [r for r in panel if r["sample"] == str(sample)]
            for key in short:
                short[key] += 2 * sum(r[key] for r in frame) < len(frame)
            if family[0] == "K":
                centres.append(median(r["mid"] for r in frame))
    require(short == {"ends": 27, "diff": 10}, f"frames below half: {short}")
    require(
        (round(min(centres), 1), round(max(centres), 1)) == (-5.9, 9.4),
        "frame centres in the recall families",
    )
    far = {r["pair"] for r in rows if r["family"][0] == "C" and abs(r["mid"]) > 800}
    require(far == {"32", "64", "240"}, "pairs with an extreme centre")
    for key, label in [("ends", "both-ends rule "), ("diff", "difference rule")]:
        rates = [target[key == "diff"] for target in expected.values()]
        print(
            f"LRC-00-B stopped run, {label}  eligible {min(rates)} .. {max(rates)}, "
            f"{short[key]} of 48 frames below half"
        )


def rerun_gate():
    """The exploration rerun under protocol v0.4: same numbers, and the effect in both strata."""
    old = {(r["family"], r["sample"], r["pair"]): r for r in frames("explore_v03")}
    rows = frames("explore_v04")
    shared = ["A", "B", "full", "pc1", "rest", "flip", "rand", "donor"]
    require(
        all(
            r["lo_" + run] == old[r["family"], r["sample"], r["pair"]]["lo_" + run]
            for r in rows
            for run in shared
        ),
        "the rerun differs from the stopped run",
    )
    require(all(r["lo_D"] for r in rows), "log-odds of the donor run")
    expected = {  # frames, median e of pc1, of rest, median S: both ends, then difference only
        "C1": ((1157, 0.011, 0.991, 14.11), (659, 0.035, 0.974, 3.17)),
        "C2": ((915, 0.041, 0.971, 13.95), (391, 0.114, 0.877, 6.26)),
        "C3": ((959, 0.06, 0.933, 16.95), (489, 0.088, 0.885, 4.84)),
        "K1": ((557, -0.001, 0.995, 8.92), (776, -0.0, 0.997, 4.71)),
        "K2": ((743, -0.0, 0.997, 11.45), (790, 0.001, 1.001, 5.3)),
        "K3": ((886, 0.004, 0.999, 13.29), (640, -0.02, 0.991, 5.14)),
    }
    for family, target in expected.items():
        got = []
        for ends in (True, False):
            panel = [
                r
                for r in rows
                if r["family"] == family and r["diff"] and r["ends"] == ends
            ]
            effect = [
                round(
                    median(
                        (float(r["lo_A"]) - float(r["lo_" + move])) / r["s"]
                        for r in panel
                    ),
                    3,
                )
                for move in ("pc1", "rest")
            ]
            got.append((len(panel), *effect, round(median(r["s"] for r in panel), 2)))
        require(tuple(got) == target, f"LRC-00-B strata {family}: {got}")
    for i, label in enumerate(["both ends      ", "difference only"]):
        pc1, rest, scale = ([t[i][k] for t in expected.values()] for k in (1, 2, 3))
        print(
            f"LRC-00-B rerun, {label}  median e per family: "
            f"pc1 {min(pc1)} .. {max(pc1)}, rest {min(rest)} .. {max(rest)}; "
            f"median S {min(scale)} .. {max(scale)}"
        )


if __name__ == "__main__":
    check_archive()
    exchange(geometry())
    check_archive(FOLLOW, 13)
    stopped_gate()
    rerun_gate()
