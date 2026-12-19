"""LRC-00-B gate on the context stage. Standard library only.

Reads data/<stage>_context.csv, data/<stage>_checks.csv and lrc00/double.csv from the
current directory and applies withholding conditions 1 to 3 of protocol.md.
"""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ON = {"C": ["C1", "C2", "C3"], "K": ["K1", "K2", "K3"]}
OFF = ["O1", "O2"]
MOVES = ["pc1", "rest", "flip", "rand", "donor"]


def load(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def med(values, digits=3):
    values = list(values)
    return round(median(values), digits) if values else "n/a"


def share(flags):
    flags = list(flags)
    return f"{sum(flags)}/{len(flags)}" + (
        f" ({sum(flags) / len(flags):.3f})" if flags else ""
    )


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else "explore"
    checks = load(f"data/{stage}_checks.csv")
    meta = json.loads(Path(f"data/{stage}_meta.json").read_text())
    lo = defaultdict(dict)
    ratio = {}
    for r in load(f"data/{stage}_context.csv"):
        key = (r["family"], int(r["sample"]), int(r["pair"]))
        lo[key][r["recipe"]] = float(r["lo"])
        ratio[key] = float(r["ratio_c"])
    bad = {(c["family"], int(c["sample"])) for c in checks if c["valid"] != "1"}
    reasons = []

    print(f"LRC-00-B {stage} gate")
    print(
        f"commit {meta['commit']}  dirty files {meta['dirty_files']}  "
        f"torch {meta['torch']}  python {meta['python']}  threads {meta['threads']}"
    )
    print(
        f"pairs {meta['pairs']}  frames {meta['frames']}  "
        f"axis explained {meta['axis_explained']:.4f}  "
        f"sampling matches archive {meta['rng_matches_archive']}"
    )

    print("\n[2] identity and full-swap checks")
    exact = [float(c["full_max_abs"]) for c in checks if c["full_max_abs"]]
    print(
        f"frames {len(checks)}  invalid {len(bad)}  "
        f"identity max {max(float(c['identity_max_abs']) for c in checks):.2e}  "
        f"full max over K frames {max(exact):.2e} (n={len(exact)})"
    )
    if bad:
        reasons.append(f"condition 2: {len(bad)} invalid frames {sorted(bad)}")

    print("\n[1] task competence, [3] mediation")
    print(
        "family  pair-frames  LO_A>=1  LO_B<=-1  S>=1  eligible  "
        "med LO_A  med LO_B  med S  med mu  med ratio_c"
    )
    eligible = {}
    valid = {}
    for task, families in ON.items():
        for family in families:
            keys = [k for k in lo if k[0] == family and (k[0], k[1]) not in bad]
            A = {k: lo[k]["A"] for k in keys}
            B = {k: lo[k]["B"] for k in keys}
            S = {k: lo[k]["A"] - lo[k]["full"] for k in keys}
            clean = [k for k in keys if A[k] >= 1 and B[k] <= -1]
            ok = [k for k in clean if S[k] >= 1]
            for k in ok:
                eligible[k] = S[k]
            mu = med(S[k] / (A[k] - B[k]) for k in clean)
            rate = len(ok) / len(keys) if keys else 0.0
            valid[family] = rate >= 0.5
            note = ""
            if not valid[family]:
                note = "  <- condition 1"
            elif task == "C" and (mu == "n/a" or mu < 0.25):
                valid[family] = False
                note = "  <- condition 3"
            print(
                f"{family:6}  {len(keys):11}  "
                f"{sum(A[k] >= 1 for k in keys) / max(len(keys), 1):7.3f}  "
                f"{sum(B[k] <= -1 for k in keys) / max(len(keys), 1):8.3f}  "
                f"{sum(S[k] >= 1 for k in keys) / max(len(keys), 1):4.3f}  "
                f"{rate:8.3f}  {med(A.values()):8}  {med(B.values()):8}  "
                f"{med(S.values()):5}  {mu:6}  "
                f"{med(ratio[k] for k in keys):11}{note}"
            )
        count = sum(valid[f] for f in families)
        print(f"task {task}: {count} valid families")
        if count < 2:
            reasons.append(f"task {task}: {count} valid families (need 2)")

    print("\nnormalised effect e on eligible pair-frames (descriptive)")
    print("family  move   n      median e  e<=0.2  e>=0.8")
    for family in [f for fs in ON.values() for f in fs]:
        keys = [k for k in eligible if k[0] == family]
        for move in MOVES:
            e = [(lo[k]["A"] - lo[k][move]) / eligible[k] for k in keys]
            print(
                f"{family:6}  {move:5}  {len(e):5}  {med(e):8}  "
                f"{share(x <= 0.2 for x in e):>18}  {share(x >= 0.8 for x in e):>18}"
            )

    print("\noff-target families: |LO - LO_A| in nats on frames with LO_A >= 1 (descriptive)")
    print("family  med LO_A  LO_A>=1   " + "  ".join(f"{m:>6}" for m in ["B"] + MOVES))
    for family in OFF:
        keys = [k for k in lo if k[0] == family and (k[0], k[1]) not in bad]
        usable = [k for k in keys if lo[k]["A"] >= 1]
        shifts = "  ".join(
            f"{med(abs(lo[k][m] - lo[k]['A']) for k in usable):6}" for m in ["B"] + MOVES
        )
        print(
            f"{family:6}  {med(lo[k]['A'] for k in keys):8}  "
            f"{share(lo[k]['A'] >= 1 for k in keys):>16}  {shifts}"
        )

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
                        (lo[k]["A"] - lo[k][move]) / eligible[k]
                        for k in eligible
                        if k[0] in families and k[2] in pairs
                    ]
                    print(
                        f"{c:6}  {len(pairs):5}  {task:4}  {move:4}  {len(e):5}  {med(e)}"
                    )

    print("\nGATE " + ("PASS" if not reasons else "STOP"))
    for reason in reasons:
        print(" - " + reason)


if __name__ == "__main__":
    main()
