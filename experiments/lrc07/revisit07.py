"""LRC-05 post hoc baseline for the one-list decoder proposed in LRC-07."""

import csv
import gzip
import itertools
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "lrc05"


def read(old):
    for bank in "AB":
        with gzip.open(
            old / "data" / f"panel_{bank}.csv.gz", "rt", encoding="ascii", newline=""
        ) as fp:
            for name, group in itertools.groupby(
                csv.reader(itertools.islice(fp, 1, None)), lambda z: z[:7]
            ):
                i, f, axis, arm, m, o, q = name
                values = list(group)
                if arm != "map":
                    continue
                if [int(v[7]) for v in values] != list(range(8)):
                    raise ValueError("point indices")
                lo = [float(v[8]) for v in values]
                top = [int(v[9]) for v in values]
                yield (bank, int(q), axis, int(m) * int(o), lo, top)


def summarize(old):
    table = {}
    for bank, q, axis, label, lo, top in read(old):
        u = ((0, 1), (3, 2))
        w = ((0, 3), (1, 2))
        for kind, points in (
            ("corners", u if axis == "u" else w),
            ("across", w if axis == "u" else u),
            ("repeated", [(4, 6)] if axis == "u" else [(5, 7)]),
        ):
            acc = table.setdefault((q, kind), [])
            for x, y in points:
                left, right = lo[x] * label, lo[y] * label
                acc.append((left, right, top[x] == top[y]))
    for (q, kind), rows in sorted(table.items()):
        yield dict(
            q=q,
            kind=kind,
            pairs=len(rows),
            decoded=sum(a > b for a, b, _ in rows),
            binary=sum(int(a > 0) + int(b < 0) for a, b, _ in rows),
            both=sum(a > 0 > b for a, b, _ in rows),
            reverse=sum(b > 0 > a for a, b, _ in rows),
            unchanged=sum(a * b > 0 and same for a, b, same in rows),
            unchanged_correct=sum(a * b > 0 and same and a > b for a, b, same in rows),
            median=median((a - b) / 2 for a, b, _ in rows),
        )


def export(old, out):
    data = list(summarize(old))
    with out.open("x", encoding="ascii", newline="") as fp:
        w = csv.DictWriter(fp, list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


if __name__ == "__main__":
    export(OLD, Path(sys.argv[1]))
