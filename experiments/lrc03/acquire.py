"""LRC-03 last-position measurements with exact shared demonstration prefixes."""

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gap
from gap import require, base
import measure

TOLERANCE = 1e-8


def cached(model, ids, tail=3):
    """Expand each of four prefix caches to its own 20 independent queries."""
    require(
        ids.ndim == 2 and ids.shape[0] == 80 and ids.shape[1] > tail > 0, "batch shape"
    )
    # Stored order is final fragment, example list, query.
    ordered = ids.reshape(2, 4, 10, -1).permute(1, 0, 2, 3).reshape(4, 20, -1)
    stems = ordered[:, 0, :-tail].contiguous()
    require(
        bool(torch.all(ordered[:, :, :-tail] == stems[:, None, :])), "different stems"
    )
    net = model.gpt_neox
    cache = net(input_ids=stems, use_cache=True).past_key_values
    require(cache.get_seq_length() == stems.shape[1], "cache length")
    cache.batch_repeat_interleave(20)
    qs = ordered[:, :, -tail:].reshape(80, tail).contiguous()
    end = net(input_ids=qs, past_key_values=cache, use_cache=True).last_hidden_state
    state = end[:, -1].reshape(4, 2, 10, -1).permute(1, 0, 2, 3).reshape(80, -1)
    return model.embed_out(state)


def check_full(model, ids, z, x, y):
    hidden = model.gpt_neox(input_ids=ids, use_cache=False).last_hidden_state
    full = model.embed_out(hidden[:, -1])
    err = (z - full).abs().amax().item()
    require(err <= TOLERANCE, "full-logit difference")
    for a, b in zip(
        measure.readings(z, x, y), measure.readings(full, x, y), strict=True
    ):
        require(
            a[3:6] == b[3:6] and (a[0] > 0) == (b[0] > 0) and (a[0] < 0) == (b[0] < 0),
            "ranking mismatch",
        )
    return err


def load_model(weights, out, seed):
    weights = weights.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "143000.safetensors").symlink_to(weights)
    (out / "hashes.txt").write_bytes(
        (gap.HERE.parent / "lrc00/hashes.txt").read_bytes()
    )
    os.chdir(out)
    sys.path.insert(0, str(gap.HERE.parent / "lrc00"))
    import pilot

    torch.set_num_threads(measure.THREADS)
    torch.manual_seed(seed)
    model = pilot.model(143000).double()
    require(
        not model.training
        and model.config._attn_implementation == "eager"
        and torch.get_num_threads() == 8,
        "model settings",
    )
    return model


@torch.inference_mode()
def run(weights, tokenizer, out):
    out = out.resolve()
    require(out.is_relative_to(gap.HERE.parents[1] / "runs"), "use runs/")
    _, meta = measure.preflight(weights, tokenizer)
    plan = gap.manifest()
    require(gap.generate(tokenizer) == plan, "token layout drift")
    meta.update(experiment="LRC-03", panel_sha256=gap.PLAN, inputs_sha256=gap.INPUTS)
    model = load_model(weights, out, gap.SEED)
    meta.update(started_utc=measure.utc(), max_allowed_logit_error=TOLERANCE)
    Path("start.json").write_text(json.dumps(meta, indent=2) + "\n")
    h = hashlib.sha256()
    n = 0
    checks = []
    raw = Path("readouts.csv")
    start = time.monotonic()
    print("Preflight passed", flush=True)
    with raw.open("x", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(base.COLUMNS)
        for x, y, rows in gap.batches(plan):
            ids = torch.tensor([seq for _, seq in rows], dtype=torch.long)
            require(ids.shape == (80, 59), "length")
            z = cached(model, ids)
            k, kind, arm = rows[0][0][:3]
            if k in (0, 43) and arm.endswith("_0_p_p"):
                err = check_full(model, ids, z, x, y)
                checks.append(
                    dict(frame=k, kind=kind, tag=arm, max_abs_logit_error=err)
                )
            for (key, _), v in zip(rows, measure.readings(z, x, y), strict=True):
                w.writerow((*key, *v))
            n += len(rows)
            base.inputs_hash(rows, h)
            if n % 7680 == 0:
                fp.flush()
                print(
                    f"{n}/{gap.ROWS} rows, {time.monotonic() - start:.1f} s", flush=True
                )
    require(
        n == gap.ROWS and h.hexdigest() == gap.INPUTS and len(checks) == 48, "coverage"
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
    )
    Path("run.json").write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(n, meta["readouts_sha256"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
