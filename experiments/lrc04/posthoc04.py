"""Count frames with the query-side sign pattern. Descriptive, after unblinding."""

import csv
from collections import Counter
from itertools import product
from pathlib import Path


def summarize(rows):
    # Reuse only the published frame estimates. No new fits or decisions.
    wanted = set(product((1, 4), (1, 4), (0, 3), (0, 3)))
    cells = {}
    for row in rows:
        mode = row["mode"]
        cell = tuple(int(row[x]) for x in ("d", "q", "u", "v"))
        if mode not in ("h2", "h7", "clean") or cell not in wanted:
            continue
        key = (row["family"], int(row["frame"]), cell)
        values = cells.setdefault(key, {})
        if mode in values:
            raise ValueError(f"duplicate {key} {mode}")
        values[mode] = float(row["J"] if mode == "clean" else row["E"])

    result = {}
    for family, frame in product(("byte", "word"), range(22)):
        signs = positive = 0
        for cell in sorted(wanted):
            e = cells.pop((family, frame, cell))
            leader, other = ("h7", "h2") if cell[1] == 1 else ("h2", "h7")
            if e[leader] > e[other]:
                signs += 1
                positive += int(e["clean"] > 0 and e[leader] > 0)
        result[family, frame] = (signs, positive)
    if cells:
        raise ValueError("unexpected frame")
    return result


if __name__ == "__main__":
    with (Path(__file__).parent / "data/units.csv").open(newline="") as src:
        counts = summarize(csv.DictReader(src))
    print("family frame matches positive")
    for (name, i), (n, p) in counts.items():
        print(name, i, n, p)
    for name in ("byte", "word"):
        for j, key in enumerate(("matches", "positive")):
            freq = Counter(counts[name, i][j] for i in range(22))
            print(name, key, sorted(freq.items()))
