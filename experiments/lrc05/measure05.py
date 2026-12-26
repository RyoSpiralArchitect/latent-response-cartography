"""One locked run of LRC-05. No download or model selection."""

import argparse
import csv
import hashlib
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import circuit05 as c
import schema05 as s
from reference05 import Reference
from schema05 import p, require
import acquire
import measure


def collect(model, axis, r, stem, tail, xy, check=None):
    solo = stem is None
    ids = t.arange(len(tail))
    rows = ids[ids % 8 < 4]
    z, pre, state, cache = c.capture(model, stem, tail)
    lp, original = c.basic(z, xy)
    repeated = c.finish(model, state, cache, ids)
    baseline = c.compare(repeated, z)
    del repeated
    ref = None if check is None else Reference(model, stem, tail, axis, r, check, z)
    features = []
    dose = positive = 0.0
    for a in p.AXES:
        partner = c.partners(rows, a)
        geom, moves, err = c.interventions(model, state, pre, rows, partner, axis, r)
        dose = max(dose, err)
        old, other = lp[rows], lp[partner]
        features.extend([*geom, c.js(old, other)])
        for mode, h in moves.items():
            alt = c.finish(model, h, cache, rows)
            if ref:
                ref.check(a, mode, alt)
            if mode == "full" and solo:
                positive = max(positive, c.compare(alt, z[partner]))
            features.extend(c.changed(alt, xy, old, other))
    direct = [] if ref is None else ref.errors
    require(len(direct) == (0 if ref is None else 17), "direct mode count")
    width = len(s.header(solo)) - len(s.SOLO if solo else s.KEYS)
    require(width == len(original) + len(features), "schema size")
    extra = iter(zip(*(v.tolist() for v in features), strict=True))
    values = []
    for j, row in enumerate(zip(*(v.tolist() for v in original), strict=True)):
        values.append((*row, *(next(extra) if j % 8 < 4 else [""] * len(features))))
    require(len(values) == len(tail) and next(extra, None) is None, "readout count")
    return values, dict(baseline=baseline, dose=dose, solo_full=positive, direct=direct)


def batch(model, axis, points, r, fr, group, check=None):
    stem, tail = c.inputs(model.gpt_neox, fr, group, points)
    return collect(model, axis, r, stem, tail, fr["names"][:2], check)


def writer_id(i, f, group):
    return [(i, f, *cell, q, v) for cell in group for q, v in s.QUERIES]


def summarize(checks):
    return {k: max(row[k] for row in checks) for k in ("baseline", "dose", "solo_full")}


def axes_digest(h, tensor):
    h.update(tensor.contiguous().numpy().astype("<f8", copy=False).tobytes())


@t.inference_mode()
def run(weights, tokenizer, out):
    out = out.resolve()
    require(
        out.is_relative_to(p.HERE.parents[1] / "runs") and not out.exists(),
        "fresh output under runs",
    )
    _, meta = measure.preflight(weights, tokenizer)
    plan = p.manifest()
    require(p.generate(tokenizer) == plan, "token drift")
    model = acquire.load_model(weights, out, p.SEED)
    from transformers.models.gpt_neox import modeling_gpt_neox

    require(
        p.base.digest(Path(modeling_gpt_neox.__file__)) == s.SOURCE
        and model.config.hidden_size == 512
        and model.config.num_attention_heads == 8
        and len(model.gpt_neox.layers) == 6
        and model.config.bos_token_id == 0
        and model.gpt_neox.layers[2].use_parallel_residual,
        "pinned implementation",
    )
    meta.update(s.expected(), started_utc=measure.utc())
    Path("start.json").write_text(json.dumps(meta, indent=2) + "\n")
    start = time.monotonic()
    radius, axis, explained = c.fit_axis(model.gpt_neox)
    require(abs(explained - s.FRACTION) <= 1e-6 and 0 < radius < 100, "PC1 check")
    projection = hashlib.sha256()
    axes_digest(projection, axis)
    meta.update(
        radius=radius, pc1_fraction=explained, pc1_sha256=projection.hexdigest()
    )
    print("Preflight passed", flush=True)
    total = {k: 0 for k in s.FILES}
    vectors = hashlib.sha256()
    checks = []
    comparisons = []
    with ExitStack() as stack:
        streams = {
            k: stack.enter_context(
                Path(k + ".csv").open("x", encoding="ascii", newline="")
            )
            for k in s.FILES
        }
        writers = {k: csv.writer(v, lineterminator="\n") for k, v in streams.items()}
        for name, w in writers.items():
            w.writerow(s.header(name == "solo"))
        for i in range(p.N):
            points, r, err = c.plane(i, radius, axis)
            axes_digest(vectors, points)
            axes_digest(vectors, r)
            records = []
            for bos in (0, 1):
                tail = c.solo_input(model.gpt_neox, bos, points)
                values, rec = collect(
                    model, axis, r, None, tail, None, 0 if i in (0, p.N - 1) else None
                )
                if rec["direct"]:
                    comparisons.append([i, -1, bos, *rec["direct"]])
                records.append(rec)
                for v, row in enumerate(values):
                    writers["solo"].writerow((i, bos, v, *row))
                total["solo"] += len(values)
            for f in range(p.FRAMES):
                fr = p.frame(plan, i, f)
                name = s.BANKS[f // 4]
                for g, group in enumerate(s.GROUPS):
                    values, rec = batch(
                        model, axis, points, r, fr, group, s.DIRECT.get((i, f))
                    )
                    if rec["direct"]:
                        comparisons.append([i, f, g, *rec["direct"]])
                    records.append(rec)
                    for key, row in zip(writer_id(i, f, group), values, strict=True):
                        writers[name].writerow((*key, *row))
                    total[name] += len(values)
            checks.append(
                dict(plane=i, geometry=err, batches=len(records), **summarize(records))
            )
            for fp in streams.values():
                fp.flush()
            print(
                f"{i + 1}/{p.N} planes, {sum(total.values())} rows, {time.monotonic() - start:.1f} s",
                flush=True,
            )
    require(total == s.SIZE and len(comparisons) == 24, "complete panel")
    require(
        not measure.git("status", "--porcelain")
        and measure.git("rev-parse", "HEAD") == meta["commit"],
        "source changed",
    )
    meta.update(
        ended_utc=measure.utc(),
        vector_sha256=vectors.hexdigest(),
        checks=checks,
        direct=comparisons,
        sha256={k: p.base.digest(Path(k + ".csv")) for k in s.FILES},
    )
    Path("run.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print("Complete", total, meta["sha256"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
