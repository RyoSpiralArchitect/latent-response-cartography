"""LRC-01A. Rebuild contrasts from the fixed LRC-00-B second attempt, offline."""

import argparse
import csv
import hashlib
import math
from collections import Counter
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "lrc00b/data/confirm/attempt-2/confirm_frames.csv"
DIGEST = "3e73f4a00acb851e18f1ac5e82bf6e965e189d57dd2e4c49cf02b55e821bbd50"
FAMILIES = ("C1", "C2", "C3", "K1", "K2", "K3")
RULES = ("difference", "raw", "relative")


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def contrast(a, b, d, full):
    if not all(map(math.isfinite, (a, b, d, full))):
        raise ValueError("nonfinite log odds")
    mid = (a + b) / 2
    sep = a - b
    s = a - full
    x, y = a - d, b - d
    raw = a >= 1 and b <= -1
    rel = x >= 1 and y <= -1
    return dict(
        A=a,
        B=b,
        D=d,
        mid=mid,
        abs_mid=abs(mid),
        sep=sep,
        S=s,
        A_D=x,
        B_D=y,
        mid_D=mid - d,
        abs_mid_D=abs(mid - d),
        both_negative=max(a, b) < 0,
        both_positive=min(a, b) > 0,
        raw_flip=a > 0 > b,
        relative_flip=x > 0 > y,
        wrong_flip=a < 0 < b,
        relative_wrong_flip=x < 0 < y,
        raw_tie=a == 0 or b == 0,
        relative_tie=x == 0 or y == 0,
        wide_difference=sep >= 2,
        wide_raw=raw,
        wide_relative=rel,
        difference=sep >= 2 and s >= 1,
        raw=raw and s >= 1,
        relative=rel and s >= 1,
        extreme=abs(mid) > 100,
    )


def load():
    if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("unexpected source digest")
    with (HERE.parent / "lrc00b/confirm_ids.csv").open(newline="") as f:
        keys = {int(r["pair"]): (r["a"], r["b"]) for r in csv.DictReader(f)}
    data = {k: [] for k in FAMILIES}
    seen = set()
    with SOURCE.open(newline="") as f:
        for r in csv.DictReader(f):
            fam = r["family"]
            sample, pair = int(r["sample"]), int(r["pair"])
            key = fam, sample, pair
            if (
                key in seen
                or fam not in (*FAMILIES, "O1", "O2")
                or sample not in range(8)
                or r["stage"] != "confirm"
                or keys[pair] != (r["a"], r["b"])
                or r["valid"] != "1"
            ):
                raise ValueError(f"invalid archive record {key}")
            seen.add(key)
            if fam not in data:
                continue
            c = contrast(*(float(r["lo_" + k]) for k in ("A", "B", "D", "full")))
            if (
                c["difference"] != bool(int(r["eligible"]))
                or c["raw"] != bool(int(r["both_ends"]))
                or not all(
                    math.isclose(
                        c[col], float(r[col.lower()]), rel_tol=1e-12, abs_tol=1e-12
                    )
                    for col in ("sep", "mid", "S")
                )
            ):
                raise ValueError(f"derived values disagree at {key}")
            data[fam].append(dict(family=fam, sample=sample, pair=pair, **c))
    if len(seen) != 32768:
        raise ValueError("incomplete archive")
    return data


def summarize(rows):
    def counts(sub):
        result = dict(n=len(sub))
        for k in (
            "both_negative",
            "both_positive",
            "raw_flip",
            "relative_flip",
            "wrong_flip",
            "relative_wrong_flip",
            "raw_tie",
            "relative_tie",
            "wide_raw",
            "wide_relative",
            "difference",
            "raw",
            "relative",
            "extreme",
        ):
            result[k] = sum(r[k] for r in sub)
        result["gain"] = sum(r["relative"] and not r["raw"] for r in sub)
        result["loss"] = sum(r["raw"] and not r["relative"] for r in sub)
        return result

    stats = counts(rows)
    stats.update(
        {
            "on_diff_" + k: v
            for k, v in counts([r for r in rows if r["difference"]]).items()
            if k
            in (
                "raw_flip",
                "relative_flip",
                "both_negative",
                "both_positive",
                "raw_tie",
                "relative_tie",
            )
        }
    )
    for k in ("mid", "abs_mid", "sep", "D", "A_D", "B_D", "mid_D", "abs_mid_D", "S"):
        stats["med_" + k] = median(r[k] for r in rows) if rows else None
    return stats


def gate(family, rows, rule):
    # The mediation denominator must not be preselected by S.
    selected = [r for r in rows if r[rule]]
    ratios = [r["S"] / r["sep"] for r in rows if r["wide_" + rule]]
    is_c = family.startswith("C")
    mu = median(ratios) if is_c and ratios else None
    n = len(rows)
    count = len(selected)
    passed = bool(
        n and 2 * count >= n and (not is_c or (mu is not None and mu >= 0.25))
    )
    per_pair = Counter(r["pair"] for r in selected)
    return dict(
        rule=rule,
        n=n,
        eligible=count,
        rate=count / n if n else None,
        mediation_n=len(ratios) if is_c else None,
        mu=mu,
        passed=int(passed),
        pairs_ge5=sum(i >= 5 for i in per_pair.values()),
    )


def analyze(out, details=False):
    data = load()
    allrows = [row for rows in data.values() for row in rows]
    frames = []
    stats = []
    gates = []
    for fam, rows in data.items():
        for j in range(8):
            frames.append(
                dict(
                    family=fam,
                    sample=j,
                    **summarize([r for r in rows if r["sample"] == j]),
                )
            )
        panels = {
            "all": rows,
            "no_K3_2": [r for r in rows if (fam, r["sample"]) != ("K3", 2)],
            "trim_abs_mid_100": [r for r in rows if not r["extreme"]],
            "no_3_pairs": [r for r in rows if r["pair"] not in (50, 278, 337)],
        }
        for j in range(8):
            panels[f"loo_{j}"] = [r for r in rows if r["sample"] != j]
        for scenario, sub in panels.items():
            stats.append(dict(family=fam, scenario=scenario, **summarize(sub)))
            for rule in RULES:
                gates.append(
                    dict(family=fam, scenario=scenario, **gate(fam, sub, rule))
                )
    write(out / "frames.csv", frames)
    write(out / "families.csv", stats)
    write(out / "gates.csv", gates)
    if details:
        write(out / "pair_frames.csv", allrows)
    print(summarize(allrows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    analyze(args.out, args.details)
