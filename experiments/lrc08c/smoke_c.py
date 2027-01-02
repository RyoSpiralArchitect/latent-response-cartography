"""Dry run the two attention modes at full width on an untrained model."""

from collections import Counter
import csv
from io import StringIO
from pathlib import Path
import sys
import time
from unittest.mock import patch

import torch as t
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_c as job
from measure_c import c, q, require, g, run, attention
from smoke06 import random_model
from widths import reference


@t.inference_mode()
def check():
    model = random_model(512)
    frames, items, acts, meta = q.manifest()
    planes, config = g.materialize(acts, items)
    require(q.encode(config) == run.VECTORS.read_bytes(), "geometry")
    require(
        2 * (meta["base_pairs"] + meta["dense_extra_pairs"]) == c.BASE_INPUTS,
        "base prompts",
    )
    base = F.softmax
    key = 66, "hold", 0
    pc = planes[66]
    args = model, frames[key], pc
    labels = items[key]
    log = Counter()
    checks = []
    buffers = {name: StringIO() for name in c.FILES}
    writers = {k: csv.writer(v, lineterminator="\n") for k, v in buffers.items()}
    job.collect(*args, labels, log, checks, writers)
    require(
        F.softmax is base
        and log["live_geometry"] < 1e-11
        and not buffers["bridge.csv"].tell(),
        "hold trial",
    )
    require(
        log["width_prompts"] == 16 * log["brackets"]
        and log["pairs"]
        == sum(len(lab.ticks(p)) for lab in labels for p in q.PATHS)
        + log["refinements"],
        "frame budget",
    )
    require(
        buffers["widths.csv"].getvalue().count("\n") == 8 * log["brackets"],
        "sensitivity rows",
    )
    require(
        buffers["close.csv"].getvalue().count("\n") == 2 * log["brackets"],
        "narrow checks",
    )

    # Exercise all 4 widths around a fixed location even with a constant leader.
    task = (labels[0], "ray", 1569)
    lab, path, k = task
    ticks = sorted({a for w in c.WIDTHS for a in c.bounds(k, w)})
    jobs = [(lab.cell, path, u) for u in ticks]
    with attention(t.float64):
        ctx = run.Prefix(*args, "map")
        obs = dict(zip(ticks, ctx.read(jobs), strict=True))
        err = ctx.dense(jobs, ctx.forward(jobs))
    buf = StringIO()
    start = time.monotonic()
    job.sensitivity(ctx, *task, obs, csv.writer(buf, lineterminator="\n"))
    seconds = time.monotonic() - start
    require(F.softmax is base, "softmax restoration")
    buf.seek(0)
    reader = csv.reader(buf)
    # Compare against a separately batched original-precision prefix.
    legacy = run.Prefix(*args, "map")
    rows = dict(zip(ticks, legacy.read(jobs), strict=True))
    for width in c.WIDTHS:
        for tick in c.bounds(k, width):
            r = reference(reader, lab, lab.trial, path, k, width, tick)
            r.compare(rows[tick])
    require(next(reader, None) is None, "trailing widths")
    key = 66, "short", 0
    legacy_check = {}
    with patch.object(job, "compare_prior") as mock:
        for arm in ("map", "split"):
            paths = [p for p in q.PATHS if (p == "split") == (arm == "split")]
            job.endpoints(
                (model, frames[key], pc, arm), items[key], paths, log, legacy_check
            )
        require(
            len(legacy_check) == 28
            and all(set(x) == {0, q.LIMIT} for x in legacy_check.values())
            and mock.call_count == 28,
            "reference path coverage",
        )
    print(
        "Random, width 512",
        dict(log),
        "direct checks",
        len(checks) + 1,
        "max error",
        max([err] + [r[-1] for r in checks]),
        "4 reference batches s",
        round(seconds, 3),
    )


if __name__ == "__main__":
    check()
