"""One locked acquisition, using LRC-03H's verified two-key peer permutation."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules04 as r
from rules04 import l, require
import swaps
from swaps import prev
import acquire
import measure


def variable_prefix(model, ids, mode):
    """03H validates an 80-token stem. Here a 6-token suffix can leave 77 or 83."""
    require(
        ids.size(1) in (83, 89) and mode in (*r.MAIN, "all_positions"), "variable stem"
    )
    layer = model.gpt_neox.layers[2]
    peer = swaps.peers("far")
    calls = []

    def exchange(y):
        calls.append(tuple(y.shape[:2]))
        if y.size(0) == 4 or mode == "clean":
            return y
        out = y.clone()
        if mode == "all_positions":
            return y.index_select(0, peer)
        width = y.size(-1) // 8
        for i in range(8) if mode == "all" else (int(mode[-1]),):
            s = slice(i * width, (i + 1) * width)
            out[:, -1, s] = y[peer, -1, s]
        return out

    if mode == "all_positions":
        handle = layer.register_forward_hook(lambda module, args, y: exchange(y))
    else:
        handle = layer.attention.dense.register_forward_pre_hook(
            lambda module, args: (exchange(args[0]),)
        )
    try:
        with swaps.normalize(False, False):
            z = prev.read(model, ids, tail=6)
    finally:
        handle.remove()
    require(calls == [(4, ids.size(1) - 6), (80, 6)], "variable stem call counts")
    return z


def read(model, ids, q, mode, refs, full=False):
    """The final six positions include the key for all 83/86/89-token prompts."""
    require(mode in r.MODES or mode in ("all_positions", "source2", "source7"), "mode")
    if ids.size(1) != 86 and not full:
        return variable_prefix(model, ids, mode)
    inner = mode
    h = int(mode[-1]) if mode[-1] in "27" else None
    changes = {}
    if mode.startswith("rest"):
        inner = "rest"
    if mode.startswith("soft"):
        inner = "soft64" if h is None else "h_soft64"
    if mode.startswith("source"):
        inner = "source_all"
    if mode.startswith(("v", "k")):
        inner = "key_" + mode[:-1]
        changes[inner] = ((4 - q,), swaps.SOURCES[inner][1])
    shifted = mode.startswith("shift")
    visits = []

    def offset(module, args, kwargs):
        p = kwargs["position_ids"]
        visits.append(p.shape[1])
        return args, dict(kwargs, position_ids=p + 32)

    hook = None
    if shifted:
        inner = "clean" if h is None else f"h{h}"
        hook = model.gpt_neox.rotary_emb.register_forward_pre_hook(
            offset, with_kwargs=True
        )
    try:
        with patch.dict(swaps.SOURCES, changes):
            out = swaps.read(
                model, ids, "far", inner, h, refs.setdefault(r.ref(mode), {}), full=full
            )
    finally:
        if hook is not None:
            hook.remove()
    expected = [ids.size(1)] if full else [ids.size(1) - 6, 6]
    require(visits == (expected if shifted else []), "rotary offsets")
    return out


def measure_batch(model, item, writer, direct, checks):
    ident, (x, y), seqs = item
    k, family, *cell = ident
    q = cell[1]
    ids = torch.tensor(seqs, dtype=torch.long)
    peer = swaps.peers("far")
    different = ids != ids[peer]
    require(
        different.sum().item() == 80 and different[:, -2 - q].all().item(),
        "paired inputs",
    )
    values = []
    refs, full, keep = {}, {}, {}
    for mode in r.MODES:
        if mode not in r.stages(cell):
            values.extend([[""] * 80] * 3)
            continue
        z = read(model, ids, q, mode, refs)
        if mode in ("clean", "h2", "h7", "soft", "shift"):
            keep[mode] = z
        if mode in r.direct(k, cell):
            err = prev.compare(z, read(model, ids, q, mode, full, full=True))
            direct.append([*ident, mode, err])
        lo, top = prev.logits(z, x, y)
        js = [0.0] * 80 if mode == r.ref(mode) else prev.js(keep[r.ref(mode)], z)
        values.extend((lo, top, js))
    all_pos = read(model, ids, q, "all_positions", refs)
    control = [*ident, prev.compare(all_pos, keep["clean"][peer])]
    if tuple(cell) in l.CORNERS:
        for i in ("2", "7"):
            src = read(model, ids, q, "source" + i, refs)
            control.append(prev.compare(src, keep["h" + i]))
    checks.append(control)
    for (t, (m, o), label), v in zip(
        l.indices(), zip(*values, strict=True), strict=True
    ):
        writer.writerow((*ident, t, m, o, label, *v))


@torch.inference_mode()
def run(weights, tokenizer, out):
    out = out.resolve()
    require(
        out.is_relative_to(l.HERE.parents[1] / "runs") and not out.exists(),
        "fresh runs/ directory",
    )
    _, meta = measure.preflight(weights, tokenizer)
    plan = l.manifest()
    require(l.generate(tokenizer) == plan, "tokenization drift")
    model = acquire.load_model(weights, out, l.SEED)
    from transformers.models.gpt_neox import modeling_gpt_neox

    require(
        l.base.digest(Path(modeling_gpt_neox.__file__)) == l.heads.LIBRARY
        and model.config.hidden_size == 512
        and model.config.num_attention_heads == 8
        and len(model.gpt_neox.layers) == 6
        and model.gpt_neox.layers[2].use_parallel_residual,
        "pinned implementation",
    )
    meta.update(r.expected(), started_utc=measure.utc())
    Path("start.json").write_text(json.dumps(meta, indent=2) + "\n")
    raw = Path("readouts.csv")
    start = time.monotonic()
    checks, direct = [], []
    n = 0
    print("Preflight passed", flush=True)
    with raw.open("x", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(r.HEADER)
        for i, item in enumerate(l.batches(plan), 1):
            measure_batch(model, item, w, direct, checks)
            n += 80
            if i % 14 == 0:
                fp.flush()
                print(
                    f"{n}/{l.ROWS} rows, {time.monotonic() - start:.1f} s", flush=True
                )
    require(n == l.ROWS and len(checks) == 1232 and len(direct) == 224, "coverage")
    require(
        not measure.git("status", "--porcelain")
        and measure.git("rev-parse", "HEAD") == meta["commit"],
        "source changed",
    )
    meta.update(
        ended_utc=measure.utc(),
        readouts_sha256=l.base.digest(raw),
        rows=n,
        control_checks=checks,
        direct_checks=direct,
    )
    Path("run.json").write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n")
    print(n, meta["readouts_sha256"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
