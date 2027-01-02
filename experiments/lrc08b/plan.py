"""Inputs and sampling rules. This module has no model or torch dependency."""

import argparse
import csv
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib

import json
import math
from pathlib import Path
import sys
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "lrc08"))
import plan08 as a
from plan08 import old, p, require as require
import evidence06 as ev

PARENT = "48c1e328fbc51d9d151d35b34fae645b0baf5892"
PROTOCOL = "ad61c7451dafa778133fb837a51915e923e61ad7"
SEED = 208082000
DATA = HERE / "data"
LIMIT = 65536
GRID = tuple(range(0, LIMIT + 1, LIMIT // 64))
GUARD = tuple(range(0, LIMIT + 1, LIMIT // 512))
STYLES = ("short", "fresh", "hold")
FRAMES = dict(short=4, fresh=4, hold=2)
PATHS = ("AB", "CD", "BD", "AC", "ray", "arc", "turn", "split", "aim", "sham")
LOOKUP = {
    "AB": "AB",
    "CD": "CD",
    "BD": "BD",
    "AC": "AC",
    "arc": "AD",
    "turn": "AD",
    "split": "AD",
}
MAX_ADD = 900000
MAX_EDGES = 90000
MAX_Q = 7659728
H0, H1 = a.DISTANCES[0], a.DISTANCES[-1]
M0, M1 = a.M0, a.M1
SPECIAL = (4346, 1987, 3589)
SOURCES = {
    "labels.csv": "6f8a9e6ef0a6b823cfcfbe4f631c9640f9e2fb8faf41a3e042901c53ad1d35d4",
    "output.csv": "a32a6bdfed55f9b60af7c5b9abac8e860106cc4a192efabead248ebd9edb4580",
}
FILES = tuple(path + ".csv" for path in PATHS) + ("labels.csv", "close.csv")
RAW = ("trial", "tick", "lo_p", "lo_n", "top_p", "top_n", "js")
# Each final bracket has two sides and two external competitors (one per tick).
CLOSE = (
    "trial",
    "path",
    "left",
    "side",
    "jump_js",
    *(
        x + ext
        for ext in ("0", "1")
        for x in ("lo", "leader", "second", "gap", "other", "over")
    ),
)


class Label(NamedTuple):
    trial: int
    plane: int
    style: str
    frame: int
    cell: int
    m: int
    o: int
    polarity: int
    X: int
    Y: int
    split_trial: int
    split_sign: int
    matched: int
    focus: str
    systematic: int
    zero: int

    def sign(self, path):
        return self.split_sign if path == "split" else self.polarity

    def deep(self, path):
        return (path == "arc" and self.systematic) or (
            (self.focus != "-" or self.trial in SPECIAL)
            and path in ("AB", "CD", "BD", "AC", "arc")
        )

    def ticks(self, path):
        return GUARD if self.deep(path) else GRID


def encode(d):
    return json.dumps(d, indent=2, sort_keys=True, allow_nan=False).encode() + b"\n"


def frames():
    for i in a.GROUPS:
        for style in STYLES:
            for f in range(FRAMES[style]):
                yield i, style, f


def geometry(path, tick):
    """m, h, phase in radians. The end settings match the previous arithmetic."""
    require(path in PATHS and type(tick) is int and 0 <= tick <= LIMIT, "coordinate")
    t = tick / LIMIT
    h = (1 - t) * H0 + t * H1
    m = (1 - t) * M0 + t * M1
    if path == "AB":
        return M0, h, 0.0
    if path == "CD":
        return M1, h, 0.0
    if path == "AC":
        return m, H0, 0.0
    if path == "BD":
        return m, H1, 0.0
    if path == "ray":
        return M1, h * (M1 / M0), 0.0
    if path in ("aim", "sham"):
        return M1, H1, (t - 0.5) * math.pi
    if tick == 0:
        return M0, H0, 0.0
    if tick == LIMIT:
        return M1, H1, 0.0
    theta = (1 - t) * math.asin(H0) + t * (math.pi / 4)
    return math.cos(theta), math.sin(theta), 0.0


@lru_cache(maxsize=1)
def archive():
    for name, sha in SOURCES.items():
        require(old.read06.digest(a.DATA, name) == sha, "08 raw drift")
    with (a.DATA / "labels.csv").open() as fp:
        records = {int(r["trial"]): r for r in csv.DictReader(fp)}
    source = old.HERE / "audit/source.csv"
    require(
        ev.sha(source)
        == "33a64c8787d701b73f9f3e2c2b46d21d94ccc83986febe06666429921649cc2e",
        "source status",
    )
    with source.open() as fp:
        stable = {
            int(r["plane"]) for r in csv.DictReader(fp) if r["status"] == "unchanged"
        }
    keep = defaultdict(dict)
    with gzip.open(a.DATA / "output.csv.gz", "rt") as fp:
        for v in csv.DictReader(fp):
            n = int(v["trial"])
            key = v["method"]
            if records[n]["style"] != "padded" and key.split("_")[0] in a.PRIMARY:
                keep[n][key] = (
                    float(v["lo_p"]),
                    float(v["lo_n"]),
                    int(v["top_p"]),
                    int(v["top_n"]),
                    float(v["js"]),
                )
    matched = set()
    focus = {}
    for n, z in keep.items():
        rowinfo = records[n]
        if (
            rowinfo["arm"] != "map"
            or rowinfo["style"] != "short"
            or int(rowinfo["plane"]) not in stable
        ):
            continue
        pos, neg, p1, n1, _ = z["A_read"]
        if (pos > 0) != (neg > 0) or p1 != n1:
            continue
        matched.add(n)
        x, y = int(rowinfo["X"]), int(rowinfo["Y"])
        target = (x, y) if int(rowinfo["polarity"]) == 1 else (y, x)
        hits = "".join(q for q in a.PRIMARY if z[q + "_read"][2:4] == target)
        if hits in ("B", "D"):
            focus[n] = hits
    require(
        len(matched) == 807
        and Counter(focus.values()) == {"B": 8, "D": 42}
        and focus[4346] == "D",
        "old subgroup",
    )
    return records, keep, matched, focus


def build():
    panels, ids, acts, prev = a.manifest()
    index = {key: n for n, key in ids.items()}
    stocks = p.ordered(old.w.manifest()["answers"], "07d/answers")
    records, _, matched, focus = archive()
    items = {}
    tables = {}
    digest = hashlib.sha256()
    roles = {s: set() for s in STYLES}
    cases = 0
    for i, style, f in frames():
        key = i, style, f
        if style == "hold":
            off = 1536 + i * 4 + f * 2
            base = panels["short"][i, f]
            fr = p.design(74000 + i, f, base["tokens"], [*stocks[off : off + 2], 27])
            fr["tokens"] = base["tokens"].copy()
            fr["split_sign"] = 1 if f == 0 else -1
        else:
            fr = panels[style][i, f]
        tables[key] = fr
        x, y, mark = fr["names"]
        require(
            mark == 27 and x != y and not roles[style].intersection((x, y)), "answers"
        )
        roles[style].update((x, y))
        labels = []
        for j, (m, o) in enumerate(a.r.CELLS):
            pair = []
            for arm in ("map", "split"):
                if style == "hold":
                    n = a.COUNT + 8 * i + 4 * f + j + (768 if arm == "split" else 0)
                else:
                    n = index[i, f, (style, arm, m, o)]
                pre = old.stem(fr, "short", (arm, m, o))
                sg = old.answer(fr, "short", (arm, m, o))
                if style != "hold":
                    row = records[n]
                    require(
                        [int(row[k]) for k in ("polarity", "X", "Y")] == [sg, x, y],
                        "08 labels",
                    )
                require(
                    len(pre) == 48
                    and pre.count(x) == pre.count(y) == 6
                    and all(pre.count(-k) == 2 for k in range(1, 5)),
                    "prefix",
                )
                digest.update(p.serialize([n, sg, pre, old.suffix(fr, "short", 0)]))
                pair.append((n, sg))
            (n, s), (n2, s2) = pair
            lab = Label(
                n,
                i,
                style,
                f,
                j,
                m,
                o,
                s,
                x,
                y,
                n2,
                s2,
                int(n in matched),
                focus.get(n, "-"),
                int(f == 0 and j == i % 4),
                int(i in prev["zeros"]),
            )
            labels.append(lab)
            cases += sum(bool(lab.deep(path)) for path in PATHS)
        items[key] = tuple(labels)
    require(
        len(items) == 960
        and len(set(v for bag in roles.values() for v in bag)) == 1920,
        "inventory",
    )
    require(
        len(
            {
                n
                for group in items.values()
                for rowinfo in group
                for n in (rowinfo.trial, rowinfo.split_trial)
            }
        )
        == 7680,
        "identities",
    )
    require(cases <= 288 + 53 * 5 and cases >= 288, "guard selection")
    fixed = 3840 * len(PATHS) * len(GRID)
    schedule = cases * (len(GUARD) - len(GRID))
    info = dict(
        parent=PARENT,
        plan_commit=PROTOCOL,
        seed=SEED,
        inputs_sha256=digest.hexdigest(),
        prior_sha256=prev["inputs_sha256"],
        directions_sha256=prev["directions_sha256"],
        source_vectors=old.GEOMETRY,
        estimates_sha256=old.ESTIMATES,
        targets_sha256=old.TRUTH,
        zeros=prev["zeros"],
        methods=list(PATHS),
        tick_limit=LIMIT,
        base_pairs=fixed,
        dense_paths=cases,
        dense_extra_pairs=schedule,
        cap_prompts=MAX_Q,
        cap_refinements=MAX_ADD,
        cap_brackets=MAX_EDGES,
        n_trials=3840,
        labels_sha256=hashlib.sha256(
            p.serialize([rowinfo for group in items.values() for rowinfo in group])
        ).hexdigest(),
        focus={str(n): t for n, t in focus.items()},
    )
    return tables, items, acts, info


def manifest():
    r = build()
    require((HERE / "inputs.json").read_bytes() == encode(r[-1]), "changed inventory")
    return r


def full_index(plane, style, f):
    return {
        (0, 0): 0,
        (0, FRAMES[style] - 1): 1,
        (95, 0): 2,
        (95, FRAMES[style] - 1): 3,
    }.get((plane, f))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    opt = cli.parse_args()
    info = build()[-1]
    with opt.out.open("xb") as fp:
        fp.write(encode(info))
    print(info["inputs_sha256"], info["base_pairs"], info["dense_extra_pairs"])
