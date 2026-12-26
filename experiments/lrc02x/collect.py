"""One separate exploratory panel after the closed LRC-02 measurement."""

import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross as x
from cross import base, require
import measure


@torch.inference_mode()
def run(weights, tokenizer, out):
    out = out.resolve()
    require(out.is_relative_to(x.HERE.parents[1] / "runs"), "use runs/")
    # Reuse the parent environment checks and last-position readout. The
    # parent preflight only constructs token IDs and checks hashes.
    _, meta = measure.preflight(weights, tokenizer)
    plan = x.manifest()
    require(x.generate(tokenizer) == plan, "ID drift")
    meta.update(panel_sha256=x.PLAN, inputs_sha256=x.INPUTS, experiment="LRC-02X")
    out.mkdir(parents=True, exist_ok=False)
    (out / "143000.safetensors").symlink_to(weights.resolve())
    (out / "hashes.txt").write_bytes((x.HERE.parent / "lrc00/hashes.txt").read_bytes())
    os.chdir(out)
    sys.path.insert(0, str(x.HERE.parent / "lrc00"))
    import pilot

    torch.set_num_threads(measure.THREADS)
    torch.manual_seed(x.SEED)
    model = pilot.model(143000).double()
    require(
        not model.training
        and model.config._attn_implementation == "eager"
        and torch.get_num_threads() == 8,
        "model settings",
    )
    meta["started_utc"] = measure.utc()
    Path("start.json").write_text(json.dumps(meta, indent=2) + "\n")
    h = hashlib.sha256()
    raw = Path("readouts.csv")
    n = 0
    with raw.open("x", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(base.COLUMNS)
        for a, b, rows in x.batches(plan):
            ids = torch.tensor([seq for _, seq in rows], dtype=torch.long)
            states = model.gpt_neox(input_ids=ids, use_cache=False).last_hidden_state
            z = model.embed_out(states[:, -1])
            for (key, _), result in zip(rows, measure.readings(z, a, b), strict=True):
                w.writerow((*key, *result))
            n += len(rows)
            base.inputs_hash(rows, h)
            if n % 1920 == 0:
                fp.flush()
                print(f"{n}/{x.ROWS} rows", flush=True)
    require(n == x.ROWS and h.hexdigest() == x.INPUTS, "incomplete panel")
    require(
        not measure.git("status", "--porcelain")
        and measure.git("rev-parse", "HEAD") == meta["commit"],
        "source changed during measurement",
    )
    meta.update(rows=n, readouts_sha256=base.digest(raw), ended_utc=measure.utc())
    Path("run.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(n, meta["readouts_sha256"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
