"""Validate and stream all three readout tables one plane at a time."""

import csv
import gzip
import hashlib
import itertools
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import schema05 as s
from schema05 import p, require


def inspect(meta):
    require(all(meta[k] == v for k, v in s.expected().items()), "metadata")
    require(
        meta["weights_sha256"] == p.base.MODEL
        and meta["tokenizer_sha256"] == p.base.TOKENIZER
        and meta["lock_sha256"] == p.base.LOCK,
        "dependencies",
    )
    require(
        meta["device"] == "cpu"
        and meta["threads"] == 8
        and meta["dtype"] == "float64"
        and 0 < meta["radius"] < 100
        and abs(meta["pc1_fraction"] - s.FRACTION) <= 1e-6,
        "model or axis",
    )
    require(len(meta["checks"]) == p.N, "check count")
    for i, rec in enumerate(meta["checks"]):
        require(
            (rec["plane"], rec["batches"]) == (i, 42)
            and 0 <= rec["geometry"] < 1e-11
            and 0 <= rec["dose"] < 1e-10
            and 0 <= rec["solo_full"] <= s.TOL
            and 0 <= rec["baseline"] <= s.TOL,
            "plane checks",
        )
    expected = set(itertools.product([0, p.N - 1], [-1], [0, 1])) | {
        (*k, j) for k in s.DIRECT for j in range(5)
    }
    for row in meta["direct"]:
        require(
            tuple(row[:3]) in expected
            and len(row) == 20
            and all(0 <= x <= s.TOL for x in row[3:]),
            "direct comparison",
        )
        expected.remove(tuple(row[:3]))
    require(not expected and set(meta["sha256"]) == set(s.FILES), "checks missing")


def lines(folder, meta, name):
    a = folder / (name + ".csv")
    b = folder / (name + ".csv.gz")
    require(a.is_file() != b.is_file(), "one readout file required")
    h = hashlib.sha256()
    with a.open("rb") if a.is_file() else gzip.open(b, "rb") as fp:
        for line in fp:
            h.update(line)
            yield line.decode("ascii")
    require(h.hexdigest() == meta["sha256"][name], "readout digest")


def parse(raw, key, names, plan):
    solo = len(key) == 3
    require(
        len(raw) == len(names) and tuple(raw[: len(key)]) == tuple(map(str, key)),
        "shape or index",
    )
    i = key[0]
    n = len(s.COMMON) + int(not solo)
    end = len(key) + n if key[-1] >= 4 else len(raw)
    require(not any(raw[end:]), "intervention at midpoint")
    row = {}
    for j in range(len(key), end):
        k = names[j]
        if k.endswith("top"):
            value = int(raw[j])
            require(0 <= value < 50304, "winner")
        else:
            value = float(raw[j])
            require(math.isfinite(value), "nonfinite")
            if "_js" in k:
                require(0 <= value <= math.log(2) + 1e-12, "JS")
            if k.endswith(("_distance", "_length")):
                require(value >= 0, "length")
        row[k] = value
    require(
        row["margin"] > 0 and 0 <= row["entropy"] <= math.log(50304) + 1e-10,
        "unperturbed output",
    )
    if key[-1] < 4:
        for a in p.AXES:
            distance = row[a + "_distance"]
            require(
                distance > 0 and abs(row[a + "_projection"]) <= distance + 1e-12,
                "projection",
            )
    if not solo:
        x, y, _ = p.frame(plan, i, key[1])["names"]
        for k in row:
            if k.endswith("top"):
                lo = row[k[:-3] + "lo"]
                require(
                    (row[k] != x or lo > 0) and (row[k] != y or lo < 0), "top/log odds"
                )
    return row


def source(folder, meta, name, plan):
    names = s.header(name == "solo")
    tab = csv.reader(lines(folder, meta, name))
    require(tuple(next(tab)) == names, name + " header")
    for row, key in zip(tab, s.panels(name), strict=True):
        yield key, parse(row, key, names, plan)


def check_edges(rows, solo):
    for k, item in rows.items():
        v = k[-1]
        if v >= 4:
            continue
        for a in p.AXES:
            peer = rows[(*k[:-1], p.peer(v, a))]
            for field in s.GEOMETRY:
                name = a + "_" + field
                y = -peer[name] if field == "projection" else peer[name]
                require(abs(item[name] - y) < 1e-10, "reverse edge " + name)
            if solo:
                require(
                    item[a + "_full_top"] == peer["top"]
                    and item[a + "_full_js_partner"] < 1e-10
                    and abs(item[a + "_full_js"] - item[a + "_js_pair"]) < 1e-8,
                    "solo exchange",
                )


def panels(folder, plan):
    meta = json.loads((folder / "run.json").read_bytes())
    inspect(meta)
    sources = {name: source(folder, meta, name, plan) for name in s.FILES}
    for i in range(p.N):
        solo = {}
        task = {}
        for name, rows in sources.items():
            dest = solo if name == "solo" else task
            for _ in range(s.SIZE[name] // p.N):
                key, value = next(rows)
                require(key[0] == i and key[1:] not in dest, "duplicate or misplaced")
                dest[key[1:]] = value
        check_edges(solo, True)
        check_edges(task, False)
        yield i, solo, task
    require(all(next(rows, None) is None for rows in sources.values()), "extra row")
