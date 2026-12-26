"""Cross-platform check of two derived length fields. Never change an archived table."""

import argparse
import csv
import gzip
import hashlib
import io
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan05 import require

# Identity in each derived file. Every non-rest row and all other fields pass through.
SPECS = {
    "solo_moves.csv": ("step", ("plane", "bos", "edge", "source")),
    "units.csv": ("median_step", ("plane", "q", "arm", "relation")),
}


def length(d, c):
    d, c = float(d), abs(float(c))
    return math.sqrt(max(0, d**2 - c**2)), math.sqrt(max(0, d * d - c * c))


def raw(folder, stem):
    with gzip.open(
        folder / (stem + ".csv.gz"), "rt", encoding="ascii", newline=""
    ) as fp:
        yield from csv.DictReader(fp)


def expected(folder):
    # Rebuild from distances and projections in the measured rows alone.
    solo = {}
    for r in raw(folder, "solo"):
        if int(r["point"]) >= 4:
            continue
        for edge in ("u", "w"):
            key = (r["plane"], r["bos"], edge, r["point"])
            require(key not in solo, "repeated solo input")
            solo[key] = length(r[edge + "_distance"], r[edge + "_projection"])
    groups = defaultdict(list)
    for bank in ("A", "B"):
        for r in raw(folder, "panel_" + bank):
            if int(r["point"]) >= 4:
                continue
            axes = ("u", "w") if r["arm"] == "flat" else (r["axis"],)
            for edge in ("u", "w"):
                both = length(r[edge + "_distance"], r[edge + "_projection"])
                for a in axes:
                    rel = "cross" if a == edge else "hold"
                    groups[r["plane"], r["gap"], r["arm"], rel].append(both)
    require(
        len(solo) == 1536
        and len(groups) == 1152
        and all(len(g) == 256 for g in groups.values()),
        "length coverage",
    )
    medians = {k: tuple(map(median, zip(*v, strict=True))) for k, v in groups.items()}
    return {"solo_moves.csv": solo, "units.csv": medians}


def multiplied(path, lengths, check_native=True):
    # Require the local frozen score to equal the native arithmetic, exactly.
    # Produce a full second representation for byte comparison. No tolerance.
    field, cols = SPECS[path.name]
    pending = lengths.copy()
    changes = {}
    result = io.StringIO(newline="")
    writer = csv.writer(result, lineterminator="\n")
    original = io.StringIO(newline="")
    mirror = csv.writer(original, lineterminator="\n")
    with path.open(encoding="ascii", newline="") as fp:
        src = csv.reader(fp)
        fields = next(src)
        writer.writerow(fields)
        mirror.writerow(fields)
        for line, row in enumerate(src, 2):
            mirror.writerow(row)
            r = dict(zip(fields, row, strict=True))
            if r["mode"] == "rest":
                key = tuple(r[k] for k in cols)
                native, product = pending.pop(key)
                if check_native:
                    require(
                        r[field] == str(native),
                        "native length at " + str((path.name, line)),
                    )
                if r[field] != str(product):
                    changes[line] = (r[field], str(product))
                row[fields.index(field)] = str(product)
            writer.writerow(row)
    require(not pending, "missing lengths")
    require(
        original.getvalue().encode("ascii") == path.read_bytes(), "CSV byte round trip"
    )
    return result.getvalue().encode("ascii"), changes


def compare(data, calculated, pins):
    lengths = expected(data)
    expected_hashes = {
        name: sha for sha, name in (r.split() for r in pins.read_text().splitlines())
    }
    require(expected_hashes.keys() == SPECS.keys(), "portable inventory")
    for name in SPECS:
        # The original bytes have their own SHA-256 in evidence.sha256.
        ref, d1 = multiplied(data / name, lengths[name], check_native=False)
        new, d2 = multiplied(calculated / name, lengths[name])
        require(
            hashlib.sha256(ref).hexdigest() == expected_hashes[name] and ref == new,
            "multiplication replay " + name,
        )
        print(
            name,
            "rest lengths checked",
            len(lengths[name]),
            "deviations from direct multiplication (archive, host)",
            len(d1),
            len(d2),
        )


def report(data, calculated):
    lengths = expected(data)
    for name in SPECS:
        ref, d1 = multiplied(data / name, lengths[name], check_native=False)
        out, d2 = multiplied(calculated / name, lengths[name])
        require(out == ref, "comparison " + name)
        print(hashlib.sha256(out).hexdigest(), " " + name)
        for i in sorted(d1.keys() | d2.keys()):
            product = (d1.get(i) or d2[i])[1]
            print(
                name,
                i,
                SPECS[name][0],
                d1.get(i, (product,))[0],
                d2.get(i, (product,))[0],
                product,
                file=sys.stderr,
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("calculated", type=Path)
    args = cli.parse_args()
    report(args.data, args.calculated)
