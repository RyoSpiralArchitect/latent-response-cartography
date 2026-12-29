"""Parse the complete, ordered Cartesian product. Keep neighboring corners together."""

import csv
import gzip
import hashlib
import math
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel06 as h
from panel06 import d, p, require


class Read(NamedTuple):
    lo: float
    top: int
    margin: float
    js_u: float | None
    js_w: float | None


def parse(row, expected):
    require(
        len(row) == len(h.HEADER) and tuple(row[:9]) == tuple(map(str, expected)),
        "wrong row",
    )
    lo, top, gap = float(row[9]), int(row[10]), float(row[11])
    require(math.isfinite(lo) and 0 <= top < 50304 and 0 < gap < math.inf, "logits")
    if expected[3] == "map":
        u, w = map(float, row[12:])
        require(all(0 <= v <= math.log(2) + 1e-12 for v in (u, w)), "context JS")
    else:
        require(row[12:] == ["", ""], "JS on control")
        u = w = None
    return Read(lo, top, gap, u, w)


def read_file(loc, name):
    file = loc / name
    return gzip.open(str(file) + ".gz", "rb") if not file.exists() else file.open("rb")


def digest(loc, name):
    with read_file(loc, name) as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def panels(loc):
    import io

    with io.TextIOWrapper(
        read_file(loc, "context.csv"), encoding="ascii", newline=""
    ) as fp:
        rows = csv.reader(fp)
        require(tuple(next(rows)) == h.HEADER, "header")
        for i in range(d.N):
            table = {}
            for f in range(p.FRAMES):
                for key in h.keys(i, f):
                    r = parse(next(rows), key)
                    _, _, a, arm, m, o, q, k, j = key
                    if arm == "map":
                        for axis in p.AXES:
                            other = p.peer(j, axis)
                            if other < j:
                                y = table[f, a, arm, m, o, q, k, other]
                                col = 3 + p.AXES.index(axis)
                                require(r[col] == y[col], "JS pair discrepancy")
                    table[key[1:]] = r
            require(len(table) == h.READS // d.N, "duplicate key")
            yield i, table
        require(next(rows, None) is None, "extra context row")
