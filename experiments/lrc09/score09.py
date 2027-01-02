"""Frozen scoring. Select using FIND only. CONFIRM reads the committed fits, maps and ends."""

import argparse
import csv
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge09 as j
import plan09 as p
import rows09 as io
import select09 as sel
import source09 as src
from plan09 import need

MAPFILE = "map.csv.gz"


def plain(x):
    return json.loads(json.dumps(x, default=lambda v: v.tolist(), allow_nan=False))


def rate(table):
    return j.interval(j.by_set(table))


def linear(half, close):
    """Save the coefficients for verification of the nine normal equations per list."""
    x = close.reshape(*close.shape[:2], 4)
    x = np.concatenate([np.ones((*x.shape[:2], 1)), x, x**2], 2)
    gram = np.einsum("kvi,kvj->kij", x, x)
    goal = np.einsum("kvi,kcv->kic", x, half)
    return np.linalg.solve(gram, goal)


def products(d):
    # space09.Space.products from the archived, unrounded positions.
    x = np.asarray(d.places)
    x = x - x.mean(0)
    x = x / np.sqrt((x**2).mean())
    a, b = np.triu_indices(len(x), 1)
    i, k = np.triu_indices(30)
    both = x[a][:, i] * x[b][:, k] + x[a][:, k] * x[b][:, i]
    return np.column_stack([both, np.asarray(d.cos[0])[a, b], np.ones(len(a))])


class Reader:
    """The registered reader, plus a witness for each fit used to choose and draw a map."""

    def __init__(self, d):
        self.x = products(d)
        self.top = np.asarray(d.tops[0])
        self.i, self.k = np.triu_indices(len(self.top), 1)
        self.use = self.top[self.i] != self.top[self.k]
        self.a = self.x[self.use]
        self.inv = np.linalg.inv(self.a.T @ self.a)
        self.expected = j.reader(self.x, self.top)
        self.js = np.asarray(d.js[0])

    def coefficients(self, sides):
        y = j.agreement(sides)[self.i, self.k][self.use]
        beta = self.inv @ (self.a.T @ y)
        proj = self.expected(j.agreement(sides))[self.i, self.k]
        need(np.max(np.abs(self.x @ beta - proj)) < 1e-9, "reader witness")
        return beta

    def choose(self, sides):
        best, cv = j.choose(sides, self.expected, self.js)
        betas = [self.coefficients(z) for z in (sides[::2], sides[1::2], sides)]
        return dict(best=best, cv=cv, betas=betas)


def near_form(d, find):
    x = np.asarray(d.places)
    x = x - x.mean(0)
    keys = np.asarray(d.keys)
    n = len(find)
    first, second = np.split(keys, 2)
    need(len(first) == n, "keys")
    form = (
        np.linalg.pinv(first[:, 0] - first[:, 1]) @ find.mean(1) @ np.linalg.pinv(x).T
    )
    need(
        np.max(
            np.abs(
                near_scores(d, form)
                - j.learned(find, np.asarray(d.places), [first, second])
            )
        )
        < 1e-9,
        "key witness",
    )
    return form


def near_scores(d, form):
    x = np.asarray(d.places)
    keys = np.asarray(d.keys)[len(d.keys) // 2 :]
    y = (keys[:, 0] - keys[:, 1]) @ form @ (x - x.mean(0)).T
    return y - np.median(y, axis=1, keepdims=True)


def fit_find(d, f):
    half, close, keys = map(np.asarray, (f.half, f.close, f.own))
    own = j.fit(half, close)
    before = j.beyond(half, close, own)
    signs = np.sign(before)
    gate = j.gate(half, keys, signs)
    raw = j.raw(half)
    locked = dict(
        own=own,
        linear=linear(half, close),
        gate=gate,
        raw_O=rate(j.again(raw)),
        beside_O=rate(j.again(j.raw(j.beside(half, close)))),
    )
    if not gate["go on"]:
        return plain(locked), None
    reader = Reader(d)
    picked = reader.choose(signs)
    maps = j.maps(signs, reader.expected, reader.js)
    near, far = j.ends(maps[picked["best"]], reader.top, reader.js)
    from describe09 import bos_plan

    locked.update(
        bos=bos_plan(d, signs),
        pick=picked,
        raw=reader.choose(raw),
        shorter={str(n): reader.coefficients(signs[:n]) for n in (48, 96)},
        near=near,
        far=far,
        form=near_form(d, before),
    )
    return plain(locked), maps


def write_maps(folder, maps):
    with (
        (folder / MAPFILE).open("xb") as f,
        gzip.GzipFile(filename="", fileobj=f, mode="wb", mtime=0) as z,
    ):
        z.write(b"i,j,counted,embedding,solo\n")
        for a, b in zip(*np.triu_indices(len(maps[0]), 1), strict=True):
            z.write(
                f"{a},{b},{maps[0][a, b]},{maps[1][a, b]},{maps[2][a, b]}\n".encode()
            )


def read_maps(folder, n):
    out = np.zeros((3, n, n))
    with gzip.open(folder / MAPFILE, "rt") as f:
        rows = csv.reader(f)
        need(next(rows) == ["i", "j", "counted", "embedding", "solo"], "map header")
        for (i, k), row in zip(zip(*np.triu_indices(n, 1)), rows, strict=True):
            need(list(map(int, row[:2])) == [i, k] and len(row) == 5, "map order")
            out[:, i, k] = out[:, k, i] = io.real(row[2:])
    return out


def ends_report(d, pairs, before, after, kind):
    rows = []
    for a, b in pairs:
        rows.append(
            [
                kind,
                a,
                b,
                d.words[a],
                d.words[b],
                d.labels[0][a],
                d.labels[0][b],
                float(j.together(before, a, b).mean()),
                float(j.together(after, a, b).mean()),
                d.cos[0][a][b],
                d.js[0][a][b],
            ]
        )
    return rows


def confirm(d, f, c, locked, maps):
    before = j.beyond(
        np.asarray(f.half), np.asarray(f.close), np.asarray(locked["own"])
    )
    first = np.sign(before)
    half, close, keys = map(np.asarray, (c.half, c.close, c.own))
    after = j.beyond(half, close, np.asarray(locked["own"]))
    second = np.sign(after)
    gate = j.gate(half, keys, second)
    decision = dict(gate=gate, linear=linear(half, close))
    if not gate["go on"]:
        decision["read"] = j.read({}, False)
        return plain(decision), [], []
    reader = Reader(d)
    top = reader.top
    begins = np.asarray(d.begins[0])
    cos = np.asarray(d.cos)
    best = locked["pick"]["best"]
    need(
        np.max(abs(np.asarray(j.maps(first, reader.expected, reader.js)) - maps))
        < 1e-9,
        "frozen maps",
    )
    votes = [j.told(m, second) for m in maps]
    itself = j.again(second)
    usual = reader.expected(j.agreement(first))
    near, far = locked["near"], locked["far"]
    found = dict(
        map=rate(votes[best]),
        share=rate(j.share(votes[best], itself)),
        word=j.interval(j.gap(second, cos, top, begins, usual)),
        near=j.interval(j.held(second, near)),
        far=j.interval(j.held(second, far)),
    )
    decision.update(found=found, read=j.read(found), rates=[v.mean() for v in votes])
    import describe09

    detail, bins = describe09.describe(
        d,
        f,
        c,
        first,
        second,
        before,
        after,
        reader,
        locked,
        maps,
        usual,
        near_scores(d, np.asarray(locked["form"])),
    )
    decision["details"] = detail
    rows = ends_report(d, near, first, second, "near") + ends_report(
        d, far, first, second, "far"
    )
    return plain(decision), rows, bins


def write_table(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(rows)


def run(stage, out):
    need(out.resolve().is_relative_to(p.ROOT / "runs"), "use runs")
    r = p.inventory()
    ids = sel.audit(io.data("solo"), r)
    need(len(ids) >= 4 * j.FEWEST, "pool gate")
    io.receipt(io.data("find"), "find", r, ids)
    d = src.dictionary(r, ids)
    f = src.stage(r, "find", ids)
    out.mkdir()
    if stage == "find":
        locked, maps = fit_find(d, f)
        if maps is not None:
            write_maps(out, maps)
        p.save(out / "locked.json", locked)
        print(locked["gate"], locked.get("pick", {}).get("cv"), flush=True)
    else:
        io.receipt(io.data("confirm"), "confirm", r, ids)
        folder = io.data("find")
        locked = p.read(folder / "locked.json")
        need(locked["gate"]["go on"], "FIND gate")
        maps = read_maps(folder, len(ids))
        c = src.stage(r, "confirm", ids)
        result, rows, bins = confirm(d, f, c, locked, maps)
        p.save(out / "decision.json", result)
        if rows:
            write_table(
                out / "ends.csv",
                "kind i j word_i word_j top_i top_j find confirm cosine js",
                rows,
            )
            write_table(
                out / "bins.csv",
                "bin min_weight max_weight n agree same_n same_agree other_n other_agree",
                bins,
            )
        print({k: v for k, v in result.items() if k != "linear"})


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=p.STAGES)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
