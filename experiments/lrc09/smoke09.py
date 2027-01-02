"""Run the full input budget on a random network. Use a fixed dummy panel even if its own solo gate fails."""

import argparse
import sys
import time
from pathlib import Path
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure09 as m
from measure09 import io, p, need
from smoke06 import random_model


@torch.inference_mode()
def run(tokenizer, out):
    need(p.digest(tokenizer) == p.TOK_SHA, "tokenizer")
    r = p.inventory()
    timer = time.monotonic()
    out.mkdir()
    model = random_model(512)
    need(
        model.config._attn_implementation == "eager" and not model.training,
        "untrained model",
    )
    stats = dict(
        weights="random",
        seed=606,
        width=512,
        threads=torch.get_num_threads(),
        queries="first 368 candidates in hash order",
        checks={},
    )
    part = out / "solo"
    part.mkdir()
    candidates = sorted(r["candidates"])
    keep, logs = m.solo_logits(model, tokenizer, candidates, part)
    io.technical(part, "solo", r, [], [], 8230)
    del logs
    print("Random model: 8230 single inputs verified", flush=True)
    stats["solo"] = 8230
    words = r["candidates"][:368]
    for stage in p.STAGES:
        part = out / stage
        part.mkdir()
        checks, count = m.lists(model, r, stage, words, part)
        io.technical(part, stage, r, words, checks, count)
        stats[stage] = count
        stats["checks"][stage] = dict(
            n=sum(q[3] for q in checks),
            max_error=max(q[4] for q in checks),
            same_top=all(q[5] for q in checks),
        )
    stats["seconds"] = time.monotonic() - timer
    p.save(out / "smoke.json", stats)
    print(stats)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("out", type=Path)
    run(**vars(cli.parse_args()))
