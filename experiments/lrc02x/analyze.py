"""Score both bridge queries against the same examples. No model access."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import random
import sys
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross
from cross import base, require
import score


def pair(k, kind, task, first, m, o, readouts, x, y):
    result = dict(frame=k, kind=kind, task=task, first=first, m=m, o=o)
    cells = []
    sham = [1] * 4
    for t, queries in zip("pq", readouts, strict=True):
        orientation = cross.mapping(task, t, m)
        c = score.cell(queries, x, y, orientation, o)
        cells.append(c)
        for key in ("A", "B", "raw", "top_both", "s", "sham"):
            result[t + "_" + key] = c[key]
        for j in range(4):
            sham[j] *= int(
                orientation * queries[2 + j]["lo"]
                > 0
                > orientation * queries[6 + j]["lo"]
            )
    a, b = cells
    result.update(
        four=a["raw"] * b["raw"],
        four_top=a["top_both"] * b["top_both"],
        four_strong=a["strong"] * b["strong"],
        sham_four=sum(sham),
        effect=mean(c["s"] - c["sham"] for c in cells),
        js=mean(b["js"]),
        changed=sum(u != v for u, v in zip(a["winners"], b["winners"], strict=True)),
    )
    return result


def read(folder):
    meta = json.loads((folder / "run.json").read_bytes())
    for k, v in dict(
        panel_sha256=cross.PLAN,
        inputs_sha256=cross.INPUTS,
        step=143000,
        rows=cross.ROWS,
        experiment="LRC-02X",
        weights_sha256=base.MODEL,
        tokenizer_sha256=base.TOKENIZER,
        lock_sha256=base.LOCK,
        device="cpu",
        threads=8,
        dtype="float64",
    ).items():
        require(meta[k] == v, "metadata " + k)
    raw = folder / "readouts.csv"
    zipped = folder / "readouts.csv.gz"
    require(raw.is_file() != zipped.is_file(), "one raw table")
    content = (
        raw.read_bytes() if raw.is_file() else gzip.decompress(zipped.read_bytes())
    )
    require(
        hashlib.sha256(content).hexdigest() == meta["readouts_sha256"],
        "readouts digest",
    )
    source = csv.reader(io.StringIO(content.decode("ascii")), strict=True)
    require(tuple(next(source)) == base.COLUMNS, "header")
    output = []
    for x, y, batch in cross.batches(cross.manifest()):
        rows = [
            score.read_one(next(source, []), key, x, y, i >= 40)
            for i, (key, _) in enumerate(batch)
        ]
        for start in range(0, 40, 10):
            k, name, tag, m, o, _ = batch[start][0]
            task, first, _ = tag.split("_")
            values = rows[start : start + 10], rows[40 + start : 50 + start]
            output.append(pair(k, name, task, first, m, o, values, x, y))
    require(next(source, None) is None and len(output) * 20 == cross.ROWS, "coverage")
    return output


def interval(values):
    require(len(values) == 44, "frame count")
    g = random.Random(2103)
    means = sorted(sum(g.choices(values, k=44)) / 44 for _ in range(10000))
    return dict(
        mean=mean(values),
        ci95=[means[249], means[9749]],
        positive_frames=sum(v > 0 for v in values),
    )


def single(rows):
    # For each test t, hold it fixed and replace the demonstrated bridge.
    data = {(r["frame"], r["m"], r["o"], r["first"]): r for r in rows}
    pairs = []
    for (k, m, o, t), same in data.items():
        different = data[k, m, o, "q" if t == "p" else "p"]
        entry = dict(frame=k)
        for tag, r in (("hit", same), ("miss", different)):
            for field in ("raw", "top_both", "s", "sham"):
                entry[tag + "_" + field] = r[t + "_" + field]
            entry[tag + "_J"] = r[t + "_s"] - r[t + "_sham"]
        pairs.append(entry)
    require(len(pairs) == 352, "single coverage")
    return dict(
        comparisons=len(pairs),
        matched=sum(v["hit_raw"] for v in pairs),
        swapped=sum(v["miss_raw"] for v in pairs),
        gain=sum(v["hit_raw"] > v["miss_raw"] for v in pairs),
        loss=sum(v["hit_raw"] < v["miss_raw"] for v in pairs),
        top_matched=sum(v["hit_top_both"] for v in pairs),
        top_swapped=sum(v["miss_top_both"] for v in pairs),
        J_matched=mean(v["hit_J"] for v in pairs),
        J_swapped=mean(v["miss_J"] for v in pairs),
        delta_raw=interval(
            [
                mean(v["hit_raw"] - v["miss_raw"] for v in pairs if v["frame"] == k)
                for k in range(cross.N)
            ]
        ),
    )


def dual(rows):
    # Two opposite starting assignments with prompt order held fixed.
    plus = {(r["frame"], r["first"], r["m"], r["o"]): r for r in rows}
    require(len(plus) == 352, "dual coverage")
    flipped = sum(
        r["four"] * plus[k, t, -1, o]["four"]
        for (k, t, m, o), r in plus.items()
        if m == 1
    )
    per_frame = [[r for r in rows if r["frame"] == k] for k in range(cross.N)]
    counts = [sum(r["four"] for r in values) for values in per_frame]
    return dict(
        prompts=len(rows),
        four=sum(counts),
        four_strong=sum(r["four_strong"] for r in rows),
        four_top=sum(r["four_top"] for r in rows),
        both_assignments=flipped,
        sham_four=sum(r["sham_four"] for r in rows),
        any_frame=sum(n > 0 for n in counts),
        all_frame=sum(n == 8 for n in counts),
        earlier=sum(r[r["first"] + "_raw"] for r in rows),
        later=sum(r["q_raw" if r["first"] == "p" else "p_raw"] for r in rows),
        mean_J=mean(r["effect"] for r in rows),
        med_frame_J=median(mean(r["effect"] for r in values) for values in per_frame),
        positive_J=sum(mean(r["effect"] for r in values) > 0 for values in per_frame),
        changes=sum(r["changed"] for r in rows),
        mean_js=mean(r["js"] for r in rows),
        minus_sham=interval(
            [
                mean(r["four"] - r["sham_four"] / 4 for r in values)
                for values in per_frame
            ]
        ),
    )


def summarize(rows):
    return {
        name: {
            task: (single if task == "single" else dual)(
                [r for r in rows if r["kind"] == name and r["task"] == task]
            )
            for task in cross.TASKS
        }
        for name in cross.KINDS
    }


def analyze(folder, out):
    rows = read(folder)
    summary = summarize(rows)
    out.mkdir(parents=True, exist_ok=False)
    score.save(out / "cells.csv", rows)
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("input", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    print(json.dumps(analyze(args.input, args.out), indent=2))
