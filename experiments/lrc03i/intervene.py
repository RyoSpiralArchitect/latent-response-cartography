"""Bidirectional position swaps in the residual stream of frozen Pythia-70M."""

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pairs
from pairs import gap, spans, base, require
import acquire
import measure

PEER = (10 * torch.arange(8)[:, None] + torch.tensor(pairs.PEERS)).flatten()


def read(model, ids, tail, layer=None, positions=(), full=False):
    """The cached batch permutation moves whole ten-query groups, never peers."""
    seen = []

    def hook(module, inputs, y):
        require(isinstance(y, torch.Tensor) and y.ndim == 3, "block output")
        if not full and y.shape[0] == 4:
            require(y.shape[1] == ids.shape[1] - tail, "unexpected stem")
            return None
        length = ids.shape[1] if full else tail
        require(y.shape[:2] == (80, length) and not seen, "unexpected query")
        seen.append(True)
        out = y.clone()
        index = [length - tail + p for p in positions]
        out[:, index] = y[:, index].index_select(0, PEER)
        return out

    handle = None
    if layer is not None:
        require(
            layer in pairs.LAYERS
            and positions
            and all(0 <= p < tail for p in positions),
            "patch",
        )
        handle = model.gpt_neox.layers[layer - 1].register_forward_hook(hook)
    try:
        if full:
            end = model.gpt_neox(input_ids=ids, use_cache=False).last_hidden_state
            z = model.embed_out(end[:, -1])
        else:
            z = acquire.cached(model, ids, tail)
    finally:
        if handle is not None:
            handle.remove()
    require(len(seen) == int(layer is not None), "hook count")
    require(
        z.shape == (80, 50304)
        and z.dtype == torch.float64
        and torch.isfinite(z).all().item(),
        "invalid logits",
    )
    return z


def top(z):
    v, i = z.topk(2, dim=1)
    return torch.where(v[:, 0] > v[:, 1], i[:, 0], -1)


def compare(got, expected):
    err = (got - expected).abs().amax().item()
    require(
        err <= acquire.TOLERANCE and torch.equal(top(got), top(expected)),
        "logit or winner mismatch",
    )
    return err


def js(a, b):
    lp, lq = a.log_softmax(1), b.log_softmax(1)
    mid = torch.logaddexp(lp, lq) - math.log(2)
    d = 0.5 * ((lp.exp() * (lp - mid)).sum(1) + (lq.exp() * (lq - mid)).sum(1))
    require(
        d.min().item() >= -1e-12 and d.max().item() <= math.log(2) + 1e-12, "JS range"
    )
    return d.clamp_min(0).tolist()


def logits(z, x, y):
    return (z[:, x] - z[:, y]).tolist(), top(z).tolist()


def run_batch(model, batch, writer, direct, controls):
    panel, x, y, rows = batch
    pairs.validate(panel, rows)
    pos = pairs.partition(panel)
    tail = pos["T"][0] + 1
    ids = torch.tensor([seq for _, seq in rows], dtype=torch.long)
    k, kind, arm = rows[0][0][:3]
    clean = read(model, ids, tail)
    check = (
        k in (0, 43) and arm.endswith("_p_p") and arm.split("_")[2] in ("0", "mixed")
    )
    identity = dict(frame=k, kind=kind, tag=arm, panel=panel)
    if check:
        err = compare(clean, read(model, ids, tail, full=True))
        direct.append(dict(**identity, swap="clean", max_abs_logit_error=err))
    if panel == "before":
        z = read(model, ids, tail, 3, pos["G"])
        err = compare(z, clean)
        controls.append(dict(**identity, swap="prior_G", max_abs_logit_error=err))
        return 0
    z = read(model, ids, tail, 3, tuple(range(tail)))
    err = compare(z, clean.index_select(0, PEER))
    controls.append(dict(**identity, swap="all", max_abs_logit_error=err))

    orig = logits(clean, x, y)
    for layer in pairs.LAYERS:
        values = list(orig)
        for group in pairs.POS:
            z = read(model, ids, tail, layer, pos[group])
            values.extend(logits(z, x, y))
            if group == "G":
                if check and layer == 3:
                    err = compare(z, read(model, ids, tail, 3, pos["G"], full=True))
                    direct.append(dict(**identity, swap="G", max_abs_logit_error=err))
                distances = js(clean, z)
        values.append(distances)
        if panel == "pair4":
            for p in pos["G"]:
                z = read(model, ids, tail, layer, (p,))
                values.append((z[:, x] - z[:, y]).tolist())
        else:
            values.extend([[""] * 80] * 4)
        for (key, _), v in zip(rows, zip(*values, strict=True), strict=True):
            writer.writerow((*key, panel, layer, *v))
    return len(rows) * len(pairs.LAYERS)


@torch.inference_mode()
def run(weights, tokenizer, out):
    out = out.resolve()
    require(out.is_relative_to(pairs.HERE.parents[1] / "runs"), "use runs/")
    _, meta = measure.preflight(weights, tokenizer)
    a, b = gap.manifest(), spans.manifest()
    require(
        gap.generate(tokenizer) == a and spans.generate(tokenizer) == b,
        "original panels",
    )
    require(pairs.coverage(a, b) == pairs.INPUTS, "intervention inputs")
    meta.pop("panel_sha256")
    meta.update(
        experiment="LRC-03I",
        inputs_sha256=pairs.INPUTS,
        panels=[gap.PLAN, spans.PLAN],
        seed=pairs.SEED,
        max_allowed_logit_error=acquire.TOLERANCE,
    )
    model = acquire.load_model(weights, out, pairs.SEED)
    require(len(model.gpt_neox.layers) == 6, "block count")
    meta.update(started_utc=measure.utc())
    Path("start.json").write_text(json.dumps(meta, indent=2) + "\n")
    n = 0
    direct, controls = [], []
    raw = Path("readouts.csv")
    start = time.monotonic()
    print("Preflight passed", flush=True)
    with raw.open("x", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(pairs.HEADER)
        for i, batch in enumerate(pairs.batches(a, b), 1):
            n += run_batch(model, batch, w, direct, controls)
            if i % 16 == 0:
                fp.flush()
                print(
                    f"{i}/616 batches, {n}/{pairs.ROWS} rows, {time.monotonic() - start:.1f} s",
                    flush=True,
                )
    require(n == pairs.ROWS and len(direct) == 20 and len(controls) == 616, "coverage")
    require(
        not measure.git("status", "--porcelain")
        and measure.git("rev-parse", "HEAD") == meta["commit"],
        "code changed during run",
    )
    meta.update(
        rows=n,
        readouts_sha256=base.digest(raw),
        ended_utc=measure.utc(),
        direct_checks=direct,
        control_checks=controls,
    )
    Path("run.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(n, meta["readouts_sha256"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
