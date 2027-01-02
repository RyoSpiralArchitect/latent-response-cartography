"""Make one self-contained local reader for all measured words. No sampling or further fitting."""

import argparse
import base64
import csv
import gzip
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan09 as p
import rows09 as io
import audit09
import audit_fits09 as fits
import audit_maps09 as a
import source09 as src
from plan09 import need


def packed(code, values):
    fmt = struct.Struct("<" + code)
    return base64.b64encode(b"".join(fmt.pack(*v) for v in values)).decode("ascii")


def predict(rows, weights):
    """Use the other context, with the query's own vote set to zero."""
    need(len(rows) % 2 == 0, "missing context")
    need(all(row[i] == 0 for i, row in enumerate(weights)), "self vote")
    return [
        [int(a.sign(round(fits.dot(w, rows[i ^ 1]) * 1e6))) for w in weights]
        for i in range(len(rows))
    ]


def build(tokenizer=None):
    if tokenizer:
        need(p.digest(tokenizer) == p.TOK_SHA, "tokenizer")
        names = {v: k for k, v in p.read(tokenizer)["model"]["vocab"].items()}
    else:
        names = {}
    r = p.inventory()
    ids = sum(p.read(io.data("solo") / "selection.json")["sets"], [])
    lock = p.read(io.data("find") / "locked.json")
    result = p.read(io.data("confirm") / "decision.json")
    need(lock["gate"]["go on"] and result["gate"]["go on"], "no scored panel")
    d = src.dictionary(r, ids)
    pick = lock["pick"]["best"]
    n = len(ids)
    side = {}
    for s, record in [("find", lock), ("confirm", result)]:
        data = audit09.source(r, s, ids)
        side[s] = a.sides(fits.apply(data, record["linear"], lock["own"], s == "find"))
    with gzip.open(io.data("find") / "map.csv.gz", "rt") as f:
        rows = csv.DictReader(f)
        maps = list(rows)
    need(len(maps) == n * (n - 1) // 2, "map length")
    field = ["counted", "embedding", "solo"][pick]

    weights = [[0.0] * n for _ in range(n)]

    def xyz():
        for i, k in ((i, k) for i in range(n) for k in range(i + 1, n)):
            v = maps[i * (2 * n - i - 1) // 2 + k - i - 1]
            need((int(v["i"]), int(v["j"])) == (i, k), "map indexing")
            weights[i][k] = weights[k][i] = float(v[field])
            yield weights[i][k], d.js[0][i][k], d.cos[0][i][k]

    metrics = packed("ddd", xyz())
    bits = {
        s: packed("b", ((int(x),) for row in matrix for x in row))
        for s, matrix in side.items()
    }
    truth = side["confirm"]
    predictions = predict(truth, weights)
    fits.check(
        result["found"]["map"][0],
        50
        + 50
        * fits.avg(
            [fits.dot(x, y) / n for x, y in zip(truth, predictions, strict=True)]
        ),
        "reader predictions",
    )
    keys = []
    demonstrations = []
    visible = set()
    for fr in p.panel(r, "confirm"):
        need(p.first_is_x(fr), "reader assumes first assignment has X on key 1")
        keys.append([*fr["keys"], *fr["answers"]])
        visible.update(keys[-1])
        first, other = fr["lists"]
        rows = list(zip(first[::4], first[2::4], other[2::4], strict=True))
        demonstrations.append(rows)
        visible.update(first[::4])
    use = set(ids)

    def answer_rows():
        for (k, c, q), (left, u, right, v, dist) in io.responses(
            io.data("confirm"), r, "confirm", ids
        ):
            if q in use:
                visible.update([u, v])
                yield left, u, right, v

    outputs = packed("dHdH", answer_rows())
    pairs = {key: lock[key] for key in ("near", "far")}
    # Verify both directions for every displayed end against the published pair table.
    with (io.data("confirm") / "ends.csv").open(encoding="utf-8") as f:
        for (kind, i, k), row in zip(
            [(z, *pair) for z, v in pairs.items() for pair in v],
            csv.DictReader(f),
            strict=True,
        ):
            need(
                (row["kind"], int(row["i"]), int(row["j"])) == (kind, i, k),
                "end identity",
            )
            for s, x in side.items():
                fits.check(float(row[s]), fits.avg(a.held(x, i, k)))
    # Show only directly printable token names. Other leaders retain the numeric ID.
    labels = {
        w: names[w]
        for w in visible
        if w in names and names[w].replace("Ġ", " ").isascii()
    }
    return dict(
        words=d.words,
        ids=ids,
        tokens=d.labels[0],
        metrics=metrics,
        bits=bits,
        outputs=outputs,
        choice=pick,
        pairs=pairs,
        found=result["found"],
        read=result["read"],
        keys=keys,
        demonstrations=demonstrations,
        votes=packed("b", ((v,) for row in predictions for v in row)),
        names=labels,
    )


def render(out, tokenizer=None):
    obj = build(tokenizer)
    template = (p.HERE / "viewer09.html").read_text(encoding="utf-8")
    slot = "__LRC09_DATA__"
    need(template.count(slot) == 1, "reader template")
    payload = json.dumps(
        obj, ensure_ascii=True, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    with out.open("x", encoding="utf-8") as stream:
        stream.write(template.replace(slot, payload))
    print(
        len(obj["words"]),
        "words,",
        len(obj["metrics"]),
        "encoded pair characters,",
        out.stat().st_size,
        "bytes",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--tokenizer", type=Path)
    render(**vars(cli.parse_args()))
