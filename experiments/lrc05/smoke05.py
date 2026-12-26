"""Only random weights. Exercise every route and the whole-sequence controls."""

import argparse
import sys
import time
from pathlib import Path

import torch as t
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure05 as run
import read05
from measure05 import c, p, s, require


def round_trip(keys, rows, plan, solo=False):
    table = {}
    for key, row in zip(keys, rows, strict=True):
        raw = list(map(str, (*key, *row)))
        table[key] = read05.parse(raw, key, s.header(solo), plan)
    read05.check_edges(table, solo)


@t.inference_mode()
def check(width=64):
    t.set_num_threads(8 if width == 512 else 2)
    t.manual_seed(2705)
    cfg = GPTNeoXConfig(
        hidden_size=width,
        num_hidden_layers=6,
        num_attention_heads=8,
        intermediate_size=width * 4,
        vocab_size=50304,
        rotary_pct=0.25,
        attn_implementation="eager",
        tie_word_embeddings=False,
        use_parallel_residual=True,
        bos_token_id=0,
        eos_token_id=0,
    )
    model = GPTNeoXForCausalLM(cfg).double().eval()
    plan = p.manifest()
    radius, axis, explained = c.fit_axis(model.gpt_neox)
    require(0 < explained < 1, "random fit")
    require(axis[axis.abs().argmax()] > 0, "axis orientation")
    plane = 1
    points, r, err = c.plane(plane, radius, axis)
    logs = []
    start = time.monotonic()
    for bos in (0, 1):
        tail = c.solo_input(model.gpt_neox, bos, points)
        rows, rec = run.collect(model, axis, r, None, tail, None, 0)
        round_trip([(plane, bos, k) for k in range(8)], rows, plan, True)
        require(
            len(rows) == 8 and all(len(row) + 3 == len(s.header(True)) for row in rows),
            "solo",
        )
        logs.append(rec)
    for j, group in enumerate(s.GROUPS):
        fr = p.frame(plan, plane, j)
        rows, rec = run.batch(model, axis, points, r, fr, group, j % 4)
        logs.append(rec)
        keys = run.writer_id(plane, j, group)
        round_trip(keys, rows, plan)
        require(
            len(rows) == 64
            and all(
                len(row) + len(key) == len(s.header())
                and (row[-1] == "") == (key[-1] >= 4)
                for key, row in zip(keys, rows, strict=True)
            ),
            "columns",
        )
    first = time.monotonic()
    for group in s.GROUPS:
        run.batch(model, axis, points, r, fr, group)
    end = time.monotonic()
    print(
        "Random",
        width,
        "geometry",
        err,
        "checks",
        run.summarize(logs),
        "direct max",
        max(max(row["direct"]) for row in logs),
    )
    print(
        "All interventions and uncached controls",
        round(first - start, 2),
        "s. Five groups with regular checks",
        round(end - first, 2),
        "s.",
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--width", type=int, default=64, choices=(64, 512))
    check(cli.parse_args().width)
