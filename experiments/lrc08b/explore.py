"""Build a portable, offline viewer in a new file. No model or server required."""

import argparse
import base64
import csv
from contextlib import ExitStack
import gzip
import json
from itertools import groupby, pairwise
from pathlib import Path
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as q
from locations import axes
from readings import lines
from transitions import Pair


def outcome(label, path, points, details):
    """Make a compact index for browsing. Check every link to a replay."""
    x, y = int(label["X"]), int(label["Y"])
    direction = int(label["split_sign" if path == "split" else "polarity"])
    goal = (x, y) if direction == 1 else (y, x)
    codes = ["", ""]
    starts = [None, None]
    seen = set()
    q.require(points[0][0] == 0 and points[-1][0] == q.LIMIT, "ends")
    for k, u, v, p, n, _ in points:
        hits = (direction * u > 0 and direction * v < 0, (p, n) == goal)
        for j, hit in enumerate(hits):
            step = str(int(hit))
            if not codes[j].endswith(step):
                codes[j] += step
            if hit and starts[j] is None:
                starts[j] = k
    for a, b in pairwise(points):
        q.require(a[0] < b[0], "point order")
        if Pair(*a[1:]).state() != Pair(*b[1:]).state():
            left = str(a[0])
            q.require(
                b[0] == a[0] + 1 and len(details.get(left, [])) == 2, "missing replay"
            )
            seen.add(left)
    q.require(seen == set(details), "unmatched replay")
    late = starts[1] is not None and starts[0] != starts[1]
    return [*codes, len(seen), int(late)]


def packed(obj):
    raw = json.dumps(
        obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode()
    return base64.b64encode(gzip.compress(raw, compresslevel=5, mtime=0)).decode(
        "ascii"
    )


def safe_json(obj):
    return json.dumps(
        obj, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).replace("<", "\\u003c")


def names(labels, tokenizer):
    """Only materialize candidate names. Unrelated or unused IDs remain numeric."""
    ids = {int(r[k]) for r in labels for k in ("X", "Y")}
    if tokenizer is not None:
        from tokenizers import Tokenizer

        q.require(q.ev.sha(tokenizer) == q.p.base.TOKENIZER, "tokenizer")
        tok = Tokenizer.from_file(str(tokenizer))
        return {str(k): tok.decode([k]) for k in sorted(ids)}
    prior = json.loads((q.old.HERE / "audit/surfaces.json").read_bytes())
    return {k: v for k, v in prior.items() if int(k) in ids}


def payload(root, tokenizer, only):
    """Yield the index, then one independently compressed block per query pair."""
    with lines(root, "labels.csv") as inp:
        reader = csv.DictReader(inp)
        q.require(tuple(reader.fieldnames) == q.Label._fields, "label columns")
        all_labels = list(reader)
    selected = [r for r in all_labels if not only or int(r["trial"]) in only]
    subset = {r["trial"] for r in selected}
    q.require(
        len(selected) == len(subset) > 0
        and (not only or {int(n) for n in subset} == only),
        "unknown trial",
    )
    header = dict(
        projections=axes(),
        names=names(selected, tokenizer),
        labels=selected,
        paths=q.PATHS,
        theta0=math.degrees(math.asin(q.H0)),
        m0=q.M0,
        m1=q.M1,
        h0=q.H0,
        h1=q.H1,
        measurement=json.loads((root / "run.json").read_bytes()).get(
            "commit", "synthetic"
        ),
    )
    yield (
        '<script type="application/json" id="manifest">'
        + safe_json(header)
        + "</script>\n"
    )
    detail = {}
    with lines(root, "close.csv") as inp:
        reader = csv.DictReader(inp)
        q.require(tuple(reader.fieldnames) == q.CLOSE, "replay columns")
        for r in reader:
            if r["trial"] not in subset:
                continue
            key = r["trial"], r["path"]
            entry = detail.setdefault(key, {}).setdefault(r["left"], [])
            q.require(len(entry) == int(r["side"]), "side order")
            entry.append(
                [
                    float(r["jump_js"]),
                    *[
                        v
                        for k in ("0", "1")
                        for v in (
                            int(r["second" + k]),
                            float(r["gap" + k]),
                            int(r["other" + k]),
                            float(r["over" + k]),
                        )
                    ],
                ]
            )
    index = {}
    with ExitStack() as stack:
        grouped = {}
        for path in q.PATHS:
            seq = csv.reader(stack.enter_context(lines(root, path + ".csv")))
            q.require(tuple(next(seq)) == q.RAW, "trace columns")
            grouped[path] = groupby(seq, key=lambda r: r[0])
        for r in all_labels:
            n = r["trial"]
            traces = {}
            for path, stream in grouped.items():
                idx, values = next(stream)
                q.require(n == idx, "trial mismatch")
                if n not in subset:
                    continue
                points = [
                    [int(k), float(x), float(y), int(u), int(v), float(js)]
                    for _, k, x, y, u, v, js in values
                ]
                traces[path] = [points, detail.pop((n, path), {})]
            if n in subset:
                index[n] = [outcome(r, path, *traces[path]) for path in q.PATHS]
                yield f'<script type="application/octet-stream" id="t{int(n)}">{packed(traces)}</script>\n'
        q.require(
            not detail and all(next(it, None) is None for it in grouped.values()),
            "extra trace",
        )
    yield (
        '<script type="application/json" id="outcomes">'
        + safe_json(index)
        + "</script>\n"
    )


def build(root, dest, tokenizer=None, only=None):
    before, after = (q.HERE / "viewer.html").read_text().split("<!--MEASURED_POINTS-->")
    with dest.open("x", encoding="utf-8", newline="") as fp:
        fp.write(before)
        fp.writelines(payload(root, tokenizer, only))
        fp.write(after)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--trials", nargs="+", type=int)
    cli.add_argument("--tokenizer", type=Path)
    opt = cli.parse_args()
    build(q.DATA, opt.out, opt.tokenizer, set(opt.trials or []))
    print("Saved", opt.out, opt.out.stat().st_size, "bytes")
