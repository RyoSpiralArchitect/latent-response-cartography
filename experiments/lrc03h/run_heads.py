"""Frozen LRC-03H acquisition. Select on near only, before reading transfer prompts."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heads
import swaps
import contrast
from heads import base, require
from swaps import prev
import acquire
import measure


def patch_batch(model, panel, batch, chosen, first, writer, checks, controls):
    x, y, rows = batch
    k, _, tag, _, state, _ = rows[0][0]
    identity = dict(panel=panel, frame=k, tag=tag, state=state)
    ids = torch.tensor([seq for _, seq in rows])
    ref, full = {}, {}
    verify = first and k in (0, 43)
    weights = contrast.index(panel, rows)
    values = []
    j = {}
    diffs = {}
    for mode in contrast.MODES:
        if mode not in heads.stages(panel):
            values.extend([[""] * 80] * 3)
            continue
        z = swaps.read(model, ids, panel, mode, chosen, ref)
        if mode == "clean":
            clean = z
        if mode in heads.NAMES and heads.NAMES.index(mode) == chosen:
            target = z
        if mode == "soft64":
            diffs["normalizer_clean_max"] = (clean - z).abs().max().item()
        if mode == "h_soft64":
            diffs["normalizer_h_max"] = (target - z).abs().max().item()
        if verify and mode in ("clean", "all", "h0", "key_kv"):
            other = swaps.read(model, ids, panel, mode, chosen, full, full=True)
            err = prev.compare(z, other)
            checks.append(dict(**identity, mode=mode, max_abs_logit_error=err))
        lo, top = prev.logits(z, x, y)
        distances = (
            prev.js(clean, z)
            if mode in ("terminal", "all", *heads.NAMES)
            else [""] * 80
        )
        values.extend((lo, top, distances))
        j[mode] = contrast.signed(weights, lo)
    z = swaps.read(model, ids, panel, "all_positions", chosen, ref)
    diffs["all_positions_error"] = prev.compare(
        z, clean.index_select(0, swaps.peers(panel))
    )
    if panel != "near":
        z = swaps.read(model, ids, panel, "source_all", chosen, ref)
        diffs["source_all_error"] = prev.compare(z, target)
    controls.append(dict(**identity, **diffs))
    for (key, _), v in zip(rows, zip(*values, strict=True), strict=True):
        writer.writerow((panel, *key, *v))
    return j


@torch.inference_mode()
def run(weights, tokenizer, out):
    out = out.resolve()
    require(out.is_relative_to(heads.HERE.parents[1] / "runs"), "use runs/")
    _, meta = measure.preflight(weights, tokenizer)
    plans = heads.plans()
    require(heads.inputs(plans) == heads.INPUTS, "input sequences")
    require(
        heads.spans.generate(tokenizer) == plans["near"]
        and heads.matched.generate(tokenizer) == plans["four_keys"],
        "tokenization",
    )
    model = acquire.load_model(weights, out, heads.SEED)
    from transformers.models.gpt_neox import modeling_gpt_neox

    library = base.digest(Path(modeling_gpt_neox.__file__))
    require(
        library == heads.LIBRARY
        and model.config.num_attention_heads == 8
        and model.config.hidden_size == 512
        and len(model.gpt_neox.layers) == 6
        and model.gpt_neox.layers[2].use_parallel_residual,
        "pinned implementation",
    )
    meta.pop("panel_sha256")
    meta.update(
        experiment="LRC-03H",
        inputs_sha256=heads.INPUTS,
        panels=[heads.spans.PLAN, heads.matched.PLAN],
        seed=heads.SEED,
        source_sha256=library,
        max_allowed_logit_error=acquire.TOLERANCE,
        attention_softmax="float32",
        precision_control="float64",
        started_utc=measure.utc(),
    )
    Path("start.json").write_text(json.dumps(meta, indent=2) + "\n")
    raw = Path("readouts.csv")
    start = time.monotonic()
    checks, controls, dev = [], [], []
    chosen = None
    n = 0
    print("Preflight passed", flush=True)
    with raw.open("x", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(contrast.HEADER)
        for panel in heads.PANELS:
            seen = set()
            before = n
            for batch in heads.batches(panel, plans[panel]):
                k = batch[-1][0][0][0]
                j = patch_batch(
                    model, panel, batch, chosen, k not in seen, w, checks, controls
                )
                seen.add(k)
                if panel == "near":
                    dev.append(j)
                n += len(batch[-1])
                if n % 1280 == 0:
                    fp.flush()
                    print(
                        f"{n}/{heads.ROWS} rows, {time.monotonic() - start:.1f} s",
                        flush=True,
                    )
            require(
                n - before == heads.SIZE[panel] and seen == set(range(44)), "panel size"
            )
            if panel == "near":
                fp.flush()
                choice = contrast.select(dev)
                chosen = choice["selected"]
                meta.update(
                    selection=choice,
                    selected_utc=measure.utc(),
                    development_sha256=base.digest(raw),
                )
                Path("selection.json").write_text(
                    json.dumps(meta, indent=2, allow_nan=False) + "\n"
                )
                print("Development complete. Selection saved.", flush=True)
    require(
        n == heads.ROWS and len(checks) == 22 and len(controls) == 528, "run coverage"
    )
    require(
        not measure.git("status", "--porcelain")
        and measure.git("rev-parse", "HEAD") == meta["commit"],
        "code changed during run",
    )
    meta.update(
        rows=n,
        readouts_sha256=base.digest(raw),
        ended_utc=measure.utc(),
        direct_checks=checks,
        control_checks=controls,
    )
    Path("run.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(n, meta["readouts_sha256"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
