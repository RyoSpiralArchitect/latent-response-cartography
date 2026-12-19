"""Does this machine reproduce the archived LRC-00 FP64 endpoints? Standard library only.

Compares data/double.csv, freshly written by swap.py --double, with lrc00/double.csv.
Exits with status 1 when the machine is not accepted, so that a runner stops.
"""

import csv
import math
import sys
from pathlib import Path

ROWS = 2048


def load(path):
    """The table by key, and whether it is a complete panel without duplicate keys."""
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    table = {(r["condition"], r["mode"], r["pair"], float(r["t"])): r for r in rows}
    return table, len(rows) == len(table) == ROWS


def nearer(row):
    """Which endpoint the distribution is nearer to; None for a tie or a non-finite distance."""
    a, b = float(row["js_a"]), float(row["js_b"])
    if not (math.isfinite(a) and math.isfinite(b)) or a == b:
        return None
    return "a" if a < b else "b"


def main():
    (new, whole_new), (old, whole_old) = load("data/double.csv"), load("lrc00/double.csv")
    whole = whole_new and whole_old
    same_keys = whole and new.keys() == old.keys()
    same_pairs = same_keys and all(
        (new[k]["a"], new[k]["b"]) == (old[k]["a"], old[k]["b"]) for k in old
    )
    print(
        f"rows {len(new)} vs {len(old)}  complete without duplicates {whole}  "
        f"same keys {same_keys}  same pairs {same_pairs}"
    )
    if not same_pairs:
        print("ACCEPT no: the endpoint panel or the sampled pairs differ from the archive")
        return False
    conditions = sorted({k[0] for k in old})
    for col in ["ratio", "js_ab", "js_a", "js_b"]:
        worst = "  ".join(
            f"{c} {max(abs(float(new[k][col]) - float(old[k][col])) for k in old if k[0] == c):.3e}"
            for c in conditions
        )
        print(f"max abs difference {col:6} {worst}")
    ends = [k for k in old if k[3] == 1]
    undecided = sum(nearer(new[k]) is None for k in ends)
    nearest = sum(nearer(new[k]) != nearer(old[k]) for k in ends)
    tops = {
        col: sum(new[k][col] != old[k][col] for k in ends)
        for col in ["top", "top_a", "top_b"]
    }
    print(
        f"endpoints {len(ends)}  nearest-distribution changes {nearest}  "
        f"ties or non-finite distances {undecided}  top-1 changes {tops}"
    )
    print("ACCEPT " + ("yes" if nearest == 0 else "no: a nearest-distribution decision changed"))
    return nearest == 0


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
