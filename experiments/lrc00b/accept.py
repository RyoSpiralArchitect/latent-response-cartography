"""Does this machine reproduce the archived LRC-00 FP64 endpoints? Standard library only.

Compares data/double.csv, freshly written by swap.py --double, with lrc00/double.csv.
"""

import csv
from pathlib import Path


def load(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return {
            (r["condition"], r["mode"], r["pair"], float(r["t"])): r
            for r in csv.DictReader(f)
        }


def main():
    new, old = load("data/double.csv"), load("lrc00/double.csv")
    same_keys = new.keys() == old.keys()
    same_pairs = same_keys and all(
        (new[k]["a"], new[k]["b"]) == (old[k]["a"], old[k]["b"]) for k in old
    )
    print(f"rows {len(new)} vs {len(old)}  same keys {same_keys}  same pairs {same_pairs}")
    if not same_pairs:
        print("ACCEPT no: the sampled pairs differ from the archive")
        return
    for col in ["ratio", "js_ab", "js_a", "js_b"]:
        worst = max(abs(float(new[k][col]) - float(old[k][col])) for k in old)
        print(f"max abs difference {col:6} {worst:.3e}")
    ends = [k for k in old if k[3] == 1]
    nearest = sum(
        (float(new[k]["js_a"]) < float(new[k]["js_b"]))
        != (float(old[k]["js_a"]) < float(old[k]["js_b"]))
        for k in ends
    )
    tops = {
        col: sum(new[k][col] != old[k][col] for k in ends)
        for col in ["top", "top_a", "top_b"]
    }
    print(f"endpoints {len(ends)}  nearest-distribution changes {nearest}  top-1 changes {tops}")
    print("ACCEPT " + ("yes" if nearest == 0 else "no: a nearest-distribution decision changed"))


if __name__ == "__main__":
    main()
