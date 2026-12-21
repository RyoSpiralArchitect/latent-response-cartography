"""Frozen, single-pass LRC-02 readout. Run in the LRC-00-B Linux CPU environment."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel as p

THREADS = 8


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=p.HERE, text=True).strip()


def preflight(weights, tokenizer):
    p.require(not git("status", "--porcelain"), "unclean worktree")
    p.require(
        sys.version_info[:2] == (3, 12)
        and platform.machine() == "x86_64"
        and platform.system() == "Linux",
        "expected Python 3.12 Linux x86-64 CPU",
    )
    lock = p.HERE.parent / "lrc00b/requirements.lock"
    p.require(
        p.digest(lock) == p.LOCK and p.digest(weights) == p.MODEL,
        "lock or weight drift",
    )
    versions = dict(re.findall(r"^([\w.-]+)==(\S+)", lock.read_text(), re.M))
    p.require(
        len(versions) == 38
        and all(importlib.metadata.version(k) == v for k, v in versions.items()),
        "environment drift",
    )
    plan = p.manifest()
    p.require(p.generate(tokenizer) == plan, "tokenizer or panel drift")
    h = hashlib.sha256()
    n = 0
    for x, y, rows in p.batches(plan):
        p.inputs_hash(rows, h)
        n += len(rows)
    p.require(h.hexdigest() == p.INPUTS and n == p.ROWS, "input sequence drift")
    return plan, dict(
        commit=git("rev-parse", "HEAD"),
        tree=git("rev-parse", "HEAD^{tree}"),
        python=platform.python_version(),
        platform=platform.platform(),
        packages={
            name: versions[name]
            for name in ["torch", "transformers", "safetensors", "tokenizers", "numpy"]
        },
        lock_sha256=p.LOCK,
        tokenizer_sha256=p.TOKENIZER,
        weights_sha256=p.MODEL,
        panel_sha256=p.PANEL,
        inputs_sha256=p.INPUTS,
        threads=THREADS,
        device="cpu",
        dtype="float64",
        step=143000,
    )


def readings(z, x, y):
    p.require(
        z.ndim == 2
        and len(z) in (40, 80)
        and z.shape[1] == 50304
        and z.dtype == torch.float64
        and z.device.type == "cpu",
        "readout layout",
    )
    lp = z.log_softmax(1)
    p.require(torch.isfinite(lp).all().item(), "nonfinite output")
    ranks = 1 + (z > z[:, x, None]).sum(1)
    ranky = 1 + (z > z[:, y, None]).sum(1)
    top = z.topk(2, dim=1)
    winner = torch.where(top.values[:, 0] > top.values[:, 1], top.indices[:, 0], -1)
    logptop = lp.gather(1, top.indices[:, :1])[:, 0]
    js = [None] * 40
    if len(z) == 80:
        a, b = lp.chunk(2)
        mid = torch.logaddexp(a, b) - math.log(2)
        distances = 0.5 * ((a.exp() * (a - mid)).sum(1) + (b.exp() * (b - mid)).sum(1))
        p.require(
            distances.min().item() >= -1e-12
            and distances.max().item() <= math.log(2) + 1e-12,
            "JS bound",
        )
        js.extend(distances.clamp_min(0).tolist())
    return zip(
        (z[:, x] - z[:, y]).tolist(),
        lp[:, x].tolist(),
        lp[:, y].tolist(),
        ranks.tolist(),
        ranky.tolist(),
        winner.tolist(),
        logptop.tolist(),
        js,
        strict=True,
    )


@torch.inference_mode()
def run(weights, tokenizer, out):
    weights = weights.resolve()
    out = out.resolve()
    p.require(
        out.is_relative_to(p.HERE.parents[1] / "runs"), "output must be under runs/"
    )
    plan, meta = preflight(weights, tokenizer)
    out.mkdir(parents=True, exist_ok=False)
    (out / "143000.safetensors").symlink_to(weights)
    (out / "hashes.txt").write_bytes((p.HERE.parent / "lrc00/hashes.txt").read_bytes())
    os.chdir(out)
    sys.path.insert(0, str(p.HERE.parent / "lrc00"))
    import pilot

    torch.set_num_threads(THREADS)
    torch.manual_seed(p.SEED)
    model = pilot.model(143000).double()
    p.require(
        not model.training
        and model.config._attn_implementation == "eager"
        and torch.get_num_threads() == THREADS,
        "model settings",
    )
    meta["started_utc"] = utc()
    Path("start.json").write_text(json.dumps(meta, indent=2) + "\n")
    h = hashlib.sha256()
    n = 0
    start = time.monotonic()
    raw = Path("readouts.csv")
    print("Preflight passed. Starting one panel.", flush=True)
    with raw.open("x", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(p.COLUMNS)
        for i, (x, y, rows) in enumerate(p.batches(plan), 1):
            ids = torch.tensor([seq for _, seq in rows], dtype=torch.long)
            hidden = model.gpt_neox(input_ids=ids, use_cache=False).last_hidden_state
            z = model.embed_out(hidden[:, -1])
            for (key, _), result in zip(rows, readings(z, x, y), strict=True):
                w.writerow((*key, *result))
            n += len(rows)
            p.inputs_hash(rows, h)
            if i % 50 == 0:
                fp.flush()
                print(
                    f"{n}/{p.ROWS} rows, {time.monotonic() - start:.1f} s", flush=True
                )
    p.require(n == p.ROWS and h.hexdigest() == p.INPUTS, "incomplete panel")
    p.require(
        not git("status", "--porcelain") and git("rev-parse", "HEAD") == meta["commit"],
        "source changed during measurement",
    )
    meta.update(rows=n, readouts_sha256=p.digest(raw), ended_utc=utc())
    Path("run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(n, meta["readouts_sha256"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
