"""Trace numerical differences at the stopped check. No task scores or ID outputs."""

import argparse
from collections import Counter
from contextlib import contextmanager, ExitStack
from pathlib import Path
import sys
from unittest.mock import patch

import torch as t
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure08b as run
from measure08b import q, g, require, m

PLAN = "5af9a3de25aa9fc2a40577a56d03ae26dabf71c8"
KEY = (66, "hold", 0)
PATHS = [p for p in q.PATHS if p != "split"]
DIFF = 0.0002946103902559116
TOL = 1e-8


@contextmanager
def attention(dtype, layers=None, transplant=None):
    """Use only in the isolated inference process, around GPT-NeoX eager forwards."""
    base = F.softmax

    def soft(x, dim=None, _stacklevel=3, dtype_requested=None, **kwargs):
        requested = kwargs.pop("dtype", dtype_requested)
        require(
            not kwargs
            and x.dtype == t.float64
            and requested == t.float32
            and dim == -1
            and x.ndim == 4
            and x.shape[1] == 8
            and tuple(x.shape[-2:]) in ((48, 48), (2, 50), (50, 50)),
            "attention call",
        )
        result = base(x, dim=-1, dtype=dtype)
        if layers is not None:
            require(x.shape[-1] == 50, "suffix")
            if transplant is not None and len(layers) == transplant[0]:
                alt = transplant[1]
                require(
                    result[:, :, -2:].shape == alt.shape and result.dtype == alt.dtype,
                    "swap shape",
                )
                result[:, :, -2:] = alt
            layers.append((x[:, :, -2:].clone(), result[:, :, -2:].clone()))
        return result

    with patch.object(F, "softmax", soft):
        yield


def dense(ctx, tasks):
    j, tail = ctx.compose(tasks)
    full = t.cat((ctx.prefix[j], tail), dim=1)
    return ctx.model(inputs_embeds=full, use_cache=False, logits_to_keep=1).logits[
        :, -1
    ]


def traced(ctx, tasks, cached, dtype, transplant=None):
    prob = []
    hidden = []

    def record(module, args, out):
        hidden.append(out[:, -2:].clone())

    with ExitStack() as stack:
        stack.enter_context(attention(dtype, prob, transplant))
        for layer in ctx.net.layers:
            stack.enter_context(layer.register_forward_hook(record))
        z = ctx.forward(tasks) if cached else dense(ctx, tasks)
    require(len(prob) == len(hidden) == 6, "six attention calls")
    return z, prob, hidden


def maximum(a, b):
    v = float((a - b).abs().amax())
    require(0 <= v < float("inf"), "nonfinite difference")
    return v


def compare(ctx, a, b):
    require(a.shape == b.shape == (4, 50304), "edge batch")
    for x in (a, b):
        hi = x.topk(2).values
        require(bool((hi[:, 0] > hi[:, 1]).all()), "leader tie")
    return dict(
        max_abs=maximum(a, b),
        same_top=t.equal(a.argmax(1), b.argmax(1)),
        same_binary=t.equal(
            (a[:, ctx.x] - a[:, ctx.y]).sign(), (b[:, ctx.x] - b[:, ctx.y]).sign()
        ),
    )


def details(a, b):
    result = []
    for (x, p), (y, r), h, k in zip(a[1], b[1], a[2], b[2], strict=True):
        keep = x > -1e20
        require(
            t.equal(keep, y > -1e20) and int((~keep).sum()) == x.shape[0] * x.shape[1],
            "query masks",
        )
        u, v = x[keep], y[keep]
        result.append(
            dict(
                pre_softmax=maximum(u, v),
                cast_changes=int((u.to(p.dtype) != v.to(r.dtype)).sum()),
                post_softmax=maximum(p, r),
                probability_changes=int((p != r).sum()),
                block_output=maximum(h, k),
            )
        )
    return result


def probe(ctx, wide, tasks, force_swap=False):
    a = ctx.forward(tasks)
    b = dense(ctx, tasks)
    legacy = compare(ctx, a, b)
    traced_a = traced(ctx, tasks, True, t.float32)
    traced_b = traced(ctx, tasks, False, t.float32)
    drift = max(maximum(traced_a[0], a), maximum(traced_b[0], b))
    require(drift == 0, "measurement perturbation")
    layers = details(traced_a, traced_b)
    first = next((i for i, w in enumerate(layers) if w["probability_changes"]), None)
    w = traced(wide, tasks, True, t.float64)
    r = traced(wide, tasks, False, t.float64)
    alt = compare(wide, w[0], r[0])
    shift = dict(cache=compare(ctx, a, w[0]), full=compare(ctx, b, r[0]))
    swaps = None
    charge = 24
    if legacy["max_abs"] > TOL and first is not None or force_swap:
        layer = first if first is not None else 0
        swapped_a = traced(ctx, tasks, True, t.float32, (layer, traced_b[1][layer][1]))
        swapped_b = traced(ctx, tasks, False, t.float32, (layer, traced_a[1][layer][1]))
        swaps = dict(
            cache_to_full=compare(ctx, swapped_a[0], b),
            full_to_cache=compare(ctx, swapped_b[0], a),
        )
        charge += 8
    return dict(
        inputs=charge,
        legacy=legacy,
        probe_error=drift,
        layers=layers,
        first_difference=first,
        swaps=swaps,
        double=alt,
        double_layers=details(w, r),
        precision_shift=shift,
    )


def passes(x):
    return x["max_abs"] <= TOL and x["same_top"] and x["same_binary"]


def decision(records):
    failed = [row for row in records if row["legacy"]["max_abs"] > TOL]

    def isolated(row):
        first = row["first_difference"]
        if first is None:
            return False
        stage = row["layers"][first]
        return (
            stage["pre_softmax"] <= TOL
            and stage["cast_changes"] > 0
            and row["swaps"] is not None
            and all(passes(x) for x in row["swaps"].values())
        )

    return dict(
        reproduced=any(abs(row["legacy"]["max_abs"] - DIFF) <= 1e-12 for row in failed),
        rounded=bool(failed) and all(isolated(row) for row in failed),
        double_agrees=bool(records) and all(passes(row["double"]) for row in records),
    )


@t.inference_mode()
def diagnose(options):
    tables, items, acts, settings = q.manifest()
    planes, config = g.materialize(acts, items)
    require(run.VECTORS.read_bytes() == q.encode(config), "fixed geometry")
    targets = items[KEY]
    require(
        sum(len(x.ticks(p)) for p in PATHS for x in targets) == 2788, "one map frame"
    )
    if options.smoke:
        from smoke06 import random_model

        model = random_model(512)
    else:
        model, meta = m.begin(
            options.weights,
            options.tokenizer,
            options.out,
            seed=q.SEED,
            experiment="LRC-08B-N",
            protocol=PLAN,
            frame=list(KEY),
            budget=9960,
            alternate_softmax="float64",
            inputs_sha256=settings["inputs_sha256"],
            vectors_sha256=q.ev.sha(run.VECTORS),
        )
    args = model, tables[KEY], planes[KEY[0]], "map"
    ctx = run.Prefix(*args)
    with attention(t.float64):
        wide = run.Prefix(*args)
    if options.smoke:
        row = probe(ctx, wide, [(2, "arc", k) for k in (32767, 32768)], True)
        require(
            passes(row["legacy"])
            and passes(row["double"])
            and all(passes(v) for v in row["swaps"].values()),
            "smoke precision",
        )
        print("Untrained check", row["legacy"]["max_abs"], row["double"]["max_abs"])
        return
    quota = Counter()
    _, found = run.acquire(ctx, targets, PATHS, quota, 2048)
    records = []
    for p in PATHS:
        edge = next(((j, k) for j, path, k in found if path == p), None)
        if edge is None:
            continue
        j, k = edge
        trial = targets[j].trial
        row = probe(ctx, wide, [(j, p, k), (j, p, k + 1)])
        rec = dict(path=p, trial=trial, cell=j, left=k, **row)
        records.append(rec)
        with Path(p + ".json").open("xb") as fp:
            fp.write(q.encode(rec))
    verdict = decision(records)
    prompts = 2 * (2788 + quota["refinements"]) + sum(row["inputs"] for row in records)
    require(prompts <= 9960 and 0 < len(records) <= 9, "budget or missing probes")
    m.finish(
        meta,
        [row["path"] + ".json" for row in records],
        geometry=config["geometry"],
        vector_sha256=config["vector_sha256"],
        refinements=quota["refinements"],
        probes=len(records),
        total_prompts=prompts,
        checks=verdict,
    )
    print("Checks", verdict)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--smoke", action="store_true")
    for name in ("weights", "tokenizer", "out"):
        cli.add_argument(name, type=Path, nargs="?")
    opt = cli.parse_args()
    require(opt.smoke or all((opt.weights, opt.tokenizer, opt.out)), "arguments")
    diagnose(opt)
