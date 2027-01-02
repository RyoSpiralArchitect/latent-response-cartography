"""LRC-08C. Score only the FP64-attention run. Legacy computations have separate files."""

import argparse
from collections import Counter
import csv
from contextlib import ExitStack
import itertools
from pathlib import Path
import sys
import time

import torch as t
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_c as c
from plan_c import q, require, WIDTHS
import measure08b as run
from measure08b import m, g, tr
from precision import attention, dense
from readings import compare_prior


def begin(weights, tokenizer, out, info):
    """Same pinned preflight as model06, with both attention modes explicit at start."""
    out = out.resolve()
    require(
        out.is_relative_to(c.HERE.parents[1] / "runs") and not out.exists(),
        "fresh output under runs",
    )
    _, meta = m.measure.preflight(weights, tokenizer)
    del meta["panel_sha256"], meta["inputs_sha256"]
    model = m.acquire.load_model(weights, out, q.SEED)
    from transformers.models.gpt_neox import modeling_gpt_neox as impl

    require(
        q.ev.sha(Path(impl.__file__)) == m.s.SOURCE
        and model.config.hidden_size == 512
        and model.config.num_attention_heads == 8
        and len(model.gpt_neox.layers) == 6
        and model.gpt_neox.layers[2].use_parallel_residual,
        "pinned source",
    )
    radius = float(model.gpt_neox.embed_in.weight[2:50277].norm(dim=1).median())
    meta.update(
        experiment="LRC-08C",
        source_sha256=m.s.SOURCE,
        radius=radius,
        started_utc=m.measure.utc(),
        **info,
        **c.record(),
    )
    with Path("start.json").open("xb") as fp:
        fp.write(q.encode(meta))
    return model, meta


def endpoints(args, labels, paths, quota, bridge):
    """Run the same seven paths at their two endpoints in the original precision."""
    ctx = run.Prefix(*args)
    jobs = [
        (j, path, k)
        for j in range(4)
        for path in paths
        if path in q.LOOKUP
        for k in (0, q.LIMIT)
    ]
    require(len(jobs) <= run.CAP, "bridge batch")
    for (j, p, k), r in zip(jobs, ctx.read(jobs), strict=True):
        lab = labels[j]
        r.valid(lab.X, lab.Y)
        bridge.setdefault((j, p), {})[k] = r
    for j, lab in enumerate(labels):
        for p in paths:
            if p in q.LOOKUP:
                compare_prior(lab, p, bridge[j, p], quota)


def sensitivity(ctx, lab, path, k, obs, wr):
    """Each full legacy forward uses exactly two ticks and two queries per tick."""
    for width in WIDTHS:
        ticks = c.bounds(k, width)
        require(all(a in obs for a in ticks), "unsampled comparison point")
        logits = dense(ctx, [(lab.cell, path, a) for a in ticks])
        require(
            logits.dtype == t.float64
            and logits.shape == (4, 50304)
            and bool(t.isfinite(logits).all()),
            "legacy logits",
        )
        hi = logits.topk(2).values
        require(bool((hi[:, 0] > hi[:, 1]).all()), "legacy top tie")
        ids = logits.argmax(1).view(2, 2).tolist()
        odds = (logits[:, lab.X] - logits[:, lab.Y]).view(2, 2).tolist()
        lp = logits.log_softmax(1)
        js = run.c.js(lp[::2], lp[1::2]).tolist()
        for a, p, r, d in zip(ticks, odds, ids, js, strict=True):
            pair = tr.Pair(*p, *r, d)
            pair.valid(lab.X, lab.Y)
            wr.writerow((lab.trial, path, k, width, a, *pair))


def main_arm(args, labels, paths, quota, direct, writers):
    base = F.softmax
    with attention(t.float64):
        ctx = run.Prefix(*args)
        cap = c.remaining(quota["brackets"])
        records, found = run.acquire(ctx, labels, paths, quota, cap)
        c.extra_cost(quota["refinements"], quota["brackets"])
        for path in paths:
            ticks = [k for p, k in ctx.memo if p == path]
            pts = t.stack([ctx.memo[path, k] for k in ticks])
            err = ctx.pc.validate(path, ticks, pts)
            quota["live_geometry"] = max(err, quota["live_geometry"])
        direct.extend(run.check_direct(ctx, labels, paths, records, found))
        for batch in itertools.batched(found, run.CAP // 2):
            diff = ctx.brackets(batch, labels, records, writers["close.csv"].writerow)
            quota["max_bracket_dL"] = max(quota["max_bracket_dL"], diff)
    require(F.softmax is base, "precision context")
    for (j, p), obs in records.items():
        lab = labels[j]
        if lab.zero:
            for r in obs.values():
                require(
                    r.top_p == r.top_n and abs(r.pos - r.neg) <= 1e-8 and r.js <= 1e-12,
                    "fallback",
                )
                obs[0].compare(r)
        quota["pairs"] += len(obs)
        writers[p + ".csv"].writerows((lab.trial, a, *obs[a]) for a in sorted(obs))
    for j, path, k in found:
        sensitivity(ctx, labels[j], path, k, records[j, path], writers["widths.csv"])
        quota["width_prompts"] += 4 * len(WIDTHS)
    return records


def collect(model, frame, plane, labels, quota, direct, writers):
    bridge = {}
    all_records = {}
    for arm in ("map", "split"):
        paths = [p for p in q.PATHS if (p == "split") == (arm == "split")]
        args = model, frame, plane, arm
        if labels[0].style != "hold":
            endpoints(args, labels, paths, quota, bridge)
        all_records.update(main_arm(args, labels, paths, quota, direct, writers))
    for j, lab in enumerate(labels):

        def at(p, k):
            return all_records[j, p][k]

        for p in q.PATHS:
            if (j, p) in bridge:
                for k, r in bridge[j, p].items():
                    writers["bridge.csv"].writerow((p, lab.trial, k, *r))
            if lab.zero and p != "split":
                at("arc", 0).compare(at(p, 0))
        for p in ("AB", "AC"):
            at("arc", 0).compare(at(p, 0))
        for p in ("BD", "CD"):
            at("arc", q.LIMIT).compare(at(p, q.LIMIT))
        at("AB", q.LIMIT).compare(at("BD", 0))
        at("AC", q.LIMIT).compare(at("CD", 0))
        at("aim", q.LIMIT // 2).compare(at("sham", q.LIMIT // 2))


def accounting(info, quota, direct):
    core = run.counts(info, quota, direct)
    extra = c.extra_cost(quota["refinements"], quota["brackets"])
    require(
        quota["width_prompts"] == 16 * quota["brackets"]
        and quota["overlap"] * 2 == c.BRIDGE,
        "old precision checks",
    )
    core["primary_prompts"] = core["total_prompts"]
    core["total_prompts"] += c.BRIDGE + quota["width_prompts"]
    require(
        core["total_prompts"]
        == c.BASE_INPUTS + c.BRIDGE + extra + 2 * core["direct_prompts"]
        <= q.MAX_Q,
        "total",
    )
    return core


@t.inference_mode()
def measure(weights, tokenizer, out):
    tables, items, acts, info = q.manifest()
    planes, config = g.materialize(acts, items)
    require(run.VECTORS.read_bytes() == q.encode(config), "fixed vectors")
    require(
        2 * (info["base_pairs"] + info["dense_extra_pairs"]) == c.BASE_INPUTS,
        "base charge",
    )
    model, meta = begin(weights, tokenizer, out, info)
    require(meta["radius"] == config["radius"], "radius")
    direct = []
    quota = Counter(
        brackets=0,
        refinements=0,
        width_prompts=0,
        max_abs_L=0.0,
        max_abs_JS=0.0,
        max_bracket_dL=0.0,
    )
    start = time.monotonic()
    with ExitStack() as stack:
        streams = {
            name: stack.enter_context(
                Path(name).open("x", encoding="ascii", newline="")
            )
            for name in c.FILES
        }
        writers = {
            name: csv.writer(fp, lineterminator="\n") for name, fp in streams.items()
        }
        schema = {
            "labels.csv": q.Label._fields,
            "close.csv": q.CLOSE,
            "bridge.csv": ("path", *q.RAW),
            "widths.csv": c.WIDTH_HEADER,
        }
        for name, wr in writers.items():
            wr.writerow(schema.get(name, q.RAW))
        for key in q.frames():
            writers["labels.csv"].writerows(items[key])
        streams["labels.csv"].flush()
        print("Pinned CPU and precision plan verified", flush=True)
        for k, key in enumerate(q.frames(), 1):
            collect(
                model, tables[key], planes[key[0]], items[key], quota, direct, writers
            )
            if k % 10 == 0 or k == 1:
                for fp in streams.values():
                    fp.flush()
                print(f"{k}/960 frames, {time.monotonic() - start:.1f} s", flush=True)
    m.finish(
        meta,
        c.FILES,
        geometry=config["geometry"],
        vector_sha256=config["vector_sha256"],
        direct=direct,
        **accounting(info, quota, direct),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    opt = cli.parse_args()
    measure(**vars(opt))
