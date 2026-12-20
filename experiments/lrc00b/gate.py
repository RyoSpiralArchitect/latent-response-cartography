"""LRC-00-B gate on the context stage. Standard library only, Python 3.12.

Reads data/<stage>_context.csv, data/<stage>_checks.csv, data/<stage>_meta.json and
lrc00/double.csv from the current directory. Writes data/<stage>_frames.csv, one row per
pair and frame, and applies withholding conditions 1 to 3 of protocol.md.

The verdict uses the difference rule (sep >= 2, S >= 1). The both-ends rule of protocol
v0.1 to v0.3 (LO_A >= 1, LO_B <= -1, S >= 1) is reported next to it and never stops a run.
"""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import StatisticsError, correlation, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from freeze import TOLERANCE

ON = {"C": ["C1", "C2", "C3"], "K": ["K1", "K2", "K3"]}
OFF = ["O1", "O2"]
FAMILIES = ON["C"] + ON["K"] + OFF
MOVES = ["pc1", "rest", "flip", "rand", "donor"]
RUNS = ["A", "B", "D", "full"] + MOVES
FIELDS = (
    ["stage", "family", "sample", "pair", "a", "b", "valid"]
    + ["lo_" + run for run in RUNS]
    + ["ratio_c", "sep", "mid", "s", "eligible", "both_ends", "usable"]
)
STRATA = [
    ("all", lambda r: True),
    ("both-ends", lambda r: r["both_ends"]),
    ("diff-only", lambda r: not r["both_ends"]),
]


def load(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def med(values, digits=3):
    values = list(values)
    return round(median(values), digits) if values else "n/a"


def rate(flags):
    flags = list(flags)
    return f"{sum(flags) / len(flags):.3f}" if flags else "n/a"


def share(flags):
    flags = list(flags)
    return f"{sum(flags)}/{len(flags)}" + (f" ({rate(flags)})" if flags else "")


def quantile(values, q):
    values = sorted(values)
    return values[int(q * (len(values) - 1))]


def checked(stage, meta):
    """The check of every frame. Its validity is derived from the measured maxima.

    Stops unless there is one well-formed check per frame, of this stage, whose stored
    validity flag says what its values say. A frame is valid when writing the state back
    changes no probability by more than the tolerance and, where the slot is the last
    position (the K families), the full exchange gives the B run within the tolerance.
    """
    out = {}
    for c in load(f"data/{stage}_checks.csv"):
        key = (c["family"], int(c["sample"]))
        exact = c["family"][0] == "K"
        if (
            key in out
            or c["family"] not in FAMILIES
            or c["stage"] != stage
            or (c["full_max_abs"] != "") != exact
        ):
            raise SystemExit(f"malformed or repeated check: {key}")
        identity = float(c["identity_max_abs"])
        full = float(c["full_max_abs"]) if exact else None
        valid = identity <= TOLERANCE and (not exact or full <= TOLERANCE)
        if c["valid"] != str(int(valid)) or identity < 0 or (exact and full < 0):
            raise SystemExit(f"a check and its validity flag disagree: {key}")
        out[key] = dict(valid=valid, identity=identity, full=full)
    if len(out) != meta["frames"]:
        raise SystemExit(f"incomplete checks: {len(out)} rows for {meta['frames']} frames")
    return out


def frames(stage, meta):
    """One row per pair and frame: every log-odds, both eligibility rules, the O-frame rule.

    Stops unless every frame has one check and every pair-frame has every run, with one
    finite ratio_c and finite log-odds. The donor run's log-odds may be absent from a whole
    table: the first exploration run did not keep it. The values of a frame that failed its
    checks are not read: the frame is kept in the panel with empty fields and valid = 0.
    """
    checks = checked(stage, meta)
    table = {}
    for r in load(f"data/{stage}_context.csv"):
        key = (FAMILIES.index(r["family"]), int(r["sample"]), int(r["pair"]))
        frame = (r["family"], key[1])
        if frame not in checks or "lo_" + r["recipe"] in table.get(key, {}):
            raise SystemExit(f"unchecked frame or repeated run: {r['family']} {key[1:]}")
        ok = checks[frame]["valid"]
        ratio = float(r["ratio_c"]) if ok else None
        row = table.setdefault(
            key,
            dict(
                stage=r["stage"],
                family=r["family"],
                sample=key[1],
                pair=key[2],
                a=r["a"],
                b=r["b"],
                valid=int(ok),
                ratio_c=ratio,
            ),
        )
        if r["stage"] != stage or (r["a"], r["b"]) != (row["a"], row["b"]):
            raise SystemExit(f"another stage or another pair: {r['family']} {key[1:]}")
        row["lo_" + r["recipe"]] = float(r["lo"]) if ok else None
        if ok and not (
            ratio == row["ratio_c"] and math.isfinite(ratio) and math.isfinite(float(r["lo"]))
        ):
            raise SystemExit(
                "a log-odds or ratio_c is not finite in a valid frame, or ratio_c differs "
                f"between the runs of one pair-frame: {r['family']} {key[1:]}"
            )
    need = {"lo_" + run for run in RUNS if run != "D"}
    donor = {"lo_D" in row for row in table.values()}
    if (
        len(table) != meta["frames"] * meta["pairs"]
        or {(FAMILIES[f], s) for f, s, _ in table} != set(checks)
        or any(not need <= row.keys() for row in table.values())
        or len(donor) != 1
    ):
        raise SystemExit("incomplete panel: a pair-frame or one of its runs is missing")
    rows = []
    for key in sorted(table):
        row = table[key]
        rows.append(row)
        if not row["valid"]:
            continue
        A, B = row["lo_A"], row["lo_B"]
        row["sep"] = A - B
        row["mid"] = (A + B) / 2
        row["s"] = A - row["lo_full"]
        if row["family"] in OFF:
            row["usable"] = int(A >= 1)
        else:
            row["eligible"] = int(row["sep"] >= 2 and row["s"] >= 1)
            row["both_ends"] = int(A >= 1 and B <= -1 and row["s"] >= 1)
    return rows


def save(stage, rows, out="data"):
    """Write the pair-frame table."""
    with (Path(out) / f"{stage}_frames.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS, restval="")
        writer.writeheader()
        writer.writerows(rows)


def judge(task, eligible, population, mu):
    """Withholding conditions 1 and 3 for one family. mu is None when no frame qualifies."""
    if population == 0 or 2 * eligible < population:
        return False, "  <- condition 1"
    if task == "C" and (mu is None or mu < 0.25):
        return False, "  <- condition 3"
    return True, ""


def effect(row, move):
    return (row["lo_A"] - row["lo_" + move]) / row["s"]


def describe(stage, meta, rows, out="data"):
    """Print the tables that both stages report: checks, both rules, centre, strata, off-target.

    Returns the reasons to stop an exploration run, the tasks the both-ends rule withholds,
    and the valid on-target rows by family.
    """
    checks = checked(stage, meta)
    good = [r for r in rows if r["valid"]]
    bad = sorted(key for key, c in checks.items() if not c["valid"])
    on = {f: [r for r in good if r["family"] == f] for fs in ON.values() for f in fs}
    reasons, secondary = [], []

    print(
        f"commit {meta['commit']}  dirty files {meta['dirty_files']}  "
        f"torch {meta['torch']}  python {meta['python']}  threads {meta['threads']}"
    )
    print(
        f"pairs {meta['pairs']}  frames {meta['frames']}  "
        f"axis explained {meta['axis_explained']:.4f}  "
        f"sampling matches archive {meta['rng_matches_archive']}"
    )
    print(f"pair-frame table: {out}/{stage}_frames.csv, {len(rows)} rows")

    print("\n[2] identity and full-swap checks")
    passed = [c for c in checks.values() if c["valid"]]
    exact = [c["full"] for c in passed if c["full"] is not None]
    print(
        f"frames {len(checks)}  invalid {len(bad)}  over the valid frames: "
        f"identity max {max((c['identity'] for c in passed), default=float('nan')):.2e}  "
        f"full max over K frames {max(exact, default=float('nan')):.2e} (n={len(exact)})"
    )
    for key in bad:
        c = checks[key]
        full = "n/a" if c["full"] is None else f"{c['full']:.2e}"
        print(
            f"excluded by condition 2: {key[0]} sample {key[1]}  "
            f"identity {c['identity']:.2e}  full {full}"
        )
    if bad:
        reasons.append(f"condition 2: {len(bad)} invalid frames {bad}")

    print("\n[1] response separation, [3] mediation: difference rule (sep >= 2, S >= 1)")
    print(
        "family  pair-frames  sep>=2   S>=1  eligible  both-ends  diff-only  "
        "med sep  med mid  frame mid min..max  med S  med mu  med ratio_c"
    )
    for task, families in ON.items():
        count = 0
        for family in families:
            keys = on[family]
            new = [r for r in keys if r["eligible"]]
            wide = [r["s"] / r["sep"] for r in keys if r["sep"] >= 2]
            ok, note = judge(task, len(new), len(keys), median(wide) if wide else None)
            count += ok
            by_frame = [
                median(r["mid"] for r in keys if r["sample"] == s)
                for s in sorted({r["sample"] for r in keys})
            ]
            spread = f"{min(by_frame):.1f}..{max(by_frame):.1f}" if by_frame else "n/a"
            print(
                f"{family:6}  {len(keys):11}  {rate(r['sep'] >= 2 for r in keys):>6}  "
                f"{rate(r['s'] >= 1 for r in keys):>5}  {rate(r['eligible'] for r in keys):>8}  "
                f"{rate(r['both_ends'] for r in keys):>9}  "
                f"{rate(r['eligible'] and not r['both_ends'] for r in keys):>9}  "
                f"{med(r['sep'] for r in keys):7}  {med(r['mid'] for r in keys):7}  "
                f"{spread:>18}  {med(r['s'] for r in keys):5}  {med(wide):6}  "
                f"{med(r['ratio_c'] for r in keys):11}{note}"
            )
        print(f"task {task}: {count} valid families")
        if count < 2:
            reasons.append(f"task {task}: {count} valid families (need 2)")
    chosen = [r for keys in on.values() for r in keys if r["eligible"]]
    print(
        "eligible pair-frames whose A and B responses prefer the same answer: "
        + share((r["lo_A"] > 0) == (r["lo_B"] > 0) for r in chosen)
    )

    print(
        "\nsecondary, [1] task competence, [3] mediation: "
        "both-ends rule of v0.1 to v0.3 (LO_A >= 1, LO_B <= -1, S >= 1)"
    )
    print("family  LO_A>=1  LO_B<=-1  eligible  med mu")
    for task, families in ON.items():
        count = 0
        for family in families:
            keys = on[family]
            clean = [
                r["s"] / r["sep"] for r in keys if r["lo_A"] >= 1 and r["lo_B"] <= -1
            ]
            ok, note = judge(
                task,
                sum(r["both_ends"] for r in keys),
                len(keys),
                median(clean) if clean else None,
            )
            count += ok
            print(
                f"{family:6}  {rate(r['lo_A'] >= 1 for r in keys):>7}  "
                f"{rate(r['lo_B'] <= -1 for r in keys):>8}  "
                f"{rate(r['both_ends'] for r in keys):>8}  {med(clean):6}{note}"
            )
        print(f"task {task}: {count} valid families")
        if count < 2:
            secondary.append(f"task {task}")

    print("\ncentre of the two responses and the cue-free D run (descriptive)")
    print(
        "family  med mid  med LO_D  med |mid|  p90 |mid|  max |mid|  "
        "med |mid-LO_D|  rank corr  med LO_A-LO_D  med LO_D-LO_B"
    )
    for family, keys in on.items():
        size = [abs(r["mid"]) for r in keys]
        with_d = [r for r in keys if "lo_D" in r]
        try:
            corr = round(
                correlation(
                    [r["mid"] for r in with_d],
                    [r["lo_D"] for r in with_d],
                    method="ranked",
                ),
                3,
            )
        except StatisticsError:
            corr = "n/a"
        print(
            f"{family:6}  {med(r['mid'] for r in keys):7}  "
            f"{med(r['lo_D'] for r in with_d):8}  {med(size):9}  "
            f"{round(quantile(size, 0.9), 3) if size else 'n/a':9}  "
            f"{round(max(size), 1) if size else 'n/a':9}  "
            f"{med(abs(r['mid'] - r['lo_D']) for r in with_d):14}  {corr:9}  "
            f"{med(r['lo_A'] - r['lo_D'] for r in with_d):13}  "
            f"{med(r['lo_D'] - r['lo_B'] for r in with_d):13}"
        )

    print("\nnormalised effect e by stratum (descriptive; one unit is a pair-frame)")
    print(
        "family  move   stratum        n  median e  -0.2..0.2  0.8..1.2  "
        "reverse  overshoot  between"
    )
    for family, keys in on.items():
        for move in MOVES:
            for name, member in STRATA:
                e = [effect(r, move) for r in keys if r["eligible"] and member(r)]
                print(
                    f"{family:6}  {move:5}  {name:9}  {len(e):5}  {med(e):8}  "
                    f"{rate(-0.2 <= x <= 0.2 for x in e):>9}  "
                    f"{rate(0.8 <= x <= 1.2 for x in e):>8}  "
                    f"{rate(x < -0.2 for x in e):>7}  {rate(x > 1.2 for x in e):>9}  "
                    f"{rate(0.2 < x < 0.8 for x in e):>7}"
                )

    print("\noff-target families: |LO - LO_A| in nats on frames with LO_A >= 1 (descriptive)")
    print("family  med LO_A  LO_A>=1   " + "  ".join(f"{m:>6}" for m in ["B"] + MOVES))
    for family in OFF:
        keys = [r for r in good if r["family"] == family]
        usable = [r for r in keys if r["usable"]]
        shifts = "  ".join(
            f"{med(abs(r['lo_' + m] - r['lo_A']) for r in usable):6}"
            for m in ["B"] + MOVES
        )
        print(
            f"{family:6}  {med(r['lo_A'] for r in keys):8}  "
            f"{share(r['usable'] for r in keys):>16}  {shifts}"
        )
    return reasons, secondary, on


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "explore"
    if stage == "confirm":
        raise SystemExit(
            "This gate is the exploration stopping rule. The confirmation stage is judged by "
            "the analysis script, which is committed before the confirmation run."
        )
    meta = json.loads(Path(f"data/{stage}_meta.json").read_text())
    print(f"LRC-00-B {stage} gate")
    rows = frames(stage, meta)
    save(stage, rows)
    reasons, secondary, on = describe(stage, meta, rows)

    if stage == "explore":
        cls = {}
        for r in load("lrc00/double.csv"):
            if (r["condition"], r["mode"], r["t"]) == ("solo", "pc1", "1.0"):
                if r["top_a"] == r["top_b"]:
                    c = "shared"
                elif r["top"] == r["top_a"]:
                    c = "A"
                elif r["top"] == r["top_b"]:
                    c = "B"
                else:
                    c = "other"
                cls[int(r["pair"])] = c
        print("\nLRC-00 solo PC1 class of each pair vs in-context effect (descriptive)")
        print("class   pairs  task  move  n      median e")
        for c in ["A", "other", "shared", "B"]:
            pairs = {p for p, x in cls.items() if x == c}
            for task, families in ON.items():
                for move in ["pc1", "rest"]:
                    e = [
                        effect(r, move)
                        for family in families
                        for r in on[family]
                        if r["eligible"] and r["pair"] in pairs
                    ]
                    print(
                        f"{c:6}  {len(pairs):5}  {task:4}  {move:4}  {len(e):5}  {med(e)}"
                    )

    print(
        "\nsecondary analysis (both-ends rule): "
        + ("withheld for " + ", ".join(secondary) if secondary else "available")
    )
    print("GATE " + ("PASS" if not reasons else "STOP"))
    for reason in reasons:
        print(" - " + reason)
    # A runner must not go on to the rehearsal of the analysis after a stop.
    sys.exit(1 if reasons else 0)


if __name__ == "__main__":
    main()
