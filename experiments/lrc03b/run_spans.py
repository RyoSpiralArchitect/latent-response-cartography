"""LRC-03B crossed distances at a fixed 86-token length."""

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spans
from spans import require, base
from acquire import TOLERANCE, cached, check_full, load_model
import measure


@torch.inference_mode()
def run(weights, tokenizer, out):
    out = out.resolve()
    require(out.is_relative_to(spans.HERE.parents[1] / "runs"), "use runs/")
    _, meta = measure.preflight(weights, tokenizer)
    plan = spans.manifest()
    require(spans.generate(tokenizer) == plan, "token layout drift")
    meta.update(
        experiment="LRC-03B", panel_sha256=spans.PLAN, inputs_sha256=spans.INPUTS
    )
    model = load_model(weights, out, spans.SEED)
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
        for x, y, rows in spans.batches(plan):
            ids = torch.tensor([seq for _, seq in rows], dtype=torch.long)
            require(ids.shape == (80, 86), "length")
            z = cached(model, ids, tail=6)
            k, kind, arm = rows[0][0][:3]
            if (
                k in (0, 43)
                and arm.endswith("_p_p")
                and arm.split("_")[1] in ("0x0", "0x4", "4x0", "4x4")
            ):
                err = check_full(model, ids, z, x, y)
                checks.append(
                    dict(frame=k, kind=kind, tag=arm, max_abs_logit_error=err)
                )
            for (key, _), v in zip(rows, measure.readings(z, x, y), strict=True):
                w.writerow((*key, *v))
            n += len(rows)
            base.inputs_hash(rows, h)
            if n % 15360 == 0:
                fp.flush()
                print(
                    f"{n}/{spans.ROWS} rows, {time.monotonic() - start:.1f} s",
                    flush=True,
                )
    require(
        n == spans.ROWS and h.hexdigest() == spans.INPUTS and len(checks) == 48,
        "coverage",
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
