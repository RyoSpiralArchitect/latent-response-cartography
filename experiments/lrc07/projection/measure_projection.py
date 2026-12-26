"""Only literal IDs. Reuse 07b evaluation examples, changing one key in each query."""

import argparse
import csv
import json
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch as t
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_projection as plan
from plan_projection import w, p, require, sel
import read06
import measure_words as b
from measure_words import m


SOURCE = plan.HERE / "prepared"


def literal_batch(model, original, keys, f, arm, style, check):
    """The prefix keeps the original keys, even though the query uses a new ID."""
    net = model.gpt_neox
    cells = [c for c in w.CELLS if c[0] == arm]
    before = t.tensor([w.stem(original, f, cell, style) for cell in cells])
    ids = t.tensor([[key, *w.STYLES[style]] for key in keys])
    require(
        len(keys) == 16 and not bool(t.isin(ids[:, 0], before).any()),
        "literal repetition",
    )
    cache = net(input_ids=before, use_cache=True).past_key_values
    require(cache.get_seq_length() == before.size(1), "cache")
    cache.batch_repeat_interleave(16)
    z = model.embed_out(
        net(
            input_ids=ids.repeat(4, 1), past_key_values=cache, use_cache=True
        ).last_hidden_state[:, -1]
    )
    require(
        z.dtype == t.float64 and z.shape == (64, 50304) and bool(t.isfinite(z).all()),
        "readout",
    )
    top = z.topk(2)
    require(bool((top.values[:, 0] > top.values[:, 1]).all()), "top tie")
    x, y = original["frames"][f]["names"][:2]
    error = None
    if check is not None:
        seq = t.cat([before[check : check + 1].repeat(16, 1), ids], dim=1)
        direct = model(input_ids=seq, use_cache=False, logits_to_keep=1).logits[:, -1]
        part = z[check * 16 : (check + 1) * 16]
        error = m.c.compare(direct, part)
        require(
            t.equal(
                (direct[:, x] - direct[:, y]).sign(), (part[:, x] - part[:, y]).sign()
            ),
            "two choices",
        )
    lo = (z[:, x] - z[:, y]).reshape(4, 1, 8, 2).tolist()
    leaders = top.indices[:, 0].reshape(4, 1, 8, 2).tolist()
    return lo, leaders, error


@t.inference_mode()
def run(weights, tokenizer, out):
    obj = w.manifest()
    style = plan.winner()
    prior = json.loads((SOURCE / "run.json").read_bytes())
    for name in plan.PREP:
        require(read06.digest(SOURCE, name) == prior["sha256"][name], "prepared digest")
    require(
        plan.candidates(Tokenizer.from_file(str(tokenizer)), obj)
        == json.loads((SOURCE / "pool.json").read_bytes()),
        "pool",
    )
    maps = plan.reconstruct(SOURCE, obj)
    templates, _ = plan.template_hash(obj, maps, style)
    require(prior["inputs_sha256"] == templates, "template drift")
    model, receipt = m.begin(
        weights,
        tokenizer,
        out,
        plan.SEED,
        "LRC-07c",
        parent=plan.PARENT,
        plan_commit=plan.PROTOCOL,
        prepared_sha256=p.base.digest(SOURCE / "run.json"),
        style=style,
        selected_sha256=p.base.digest(plan.CAL),
        queries_sha256=p.base.digest(SOURCE / "queries.csv"),
        inputs_sha256=templates,
        panel_sha256=w.PLAN,
        groups=len(w.TEST),
    )
    direct = []
    counts = dict.fromkeys(plan.RAW, 0)
    start = time.monotonic()
    print("Preflight passed")
    with ExitStack() as stack:
        writers = {}
        for name in plan.RAW:
            fp = stack.enter_context(Path(name).open("x", encoding="ascii", newline=""))
            writers[name] = csv.writer(fp, lineterminator="\n")
            writers[name].writerow(sel.TEST)
        for k, i in enumerate(w.TEST):
            original = w.design(obj, i)
            for kind, name in zip(plan.METHODS, plan.RAW, strict=True):
                for f in range(4, 8):
                    ref = (
                        (1 if k == 0 else 3)
                        if f == 4 and i in (w.TEST[0], w.TEST[-1])
                        else None
                    )
                    for arm in ("map", "split"):
                        lo, leaders, delta = literal_batch(
                            model, original, maps[i, kind], f, arm, style, ref
                        )
                        for row in b.batch_rows(
                            i, style, f, arm, original, lo, leaders
                        ):
                            writers[name].writerow(row)
                            counts[name] += 1
                        if ref is not None:
                            direct.append([i, kind, f, arm, delta])
            print(
                f"{k + 1}/{len(w.TEST)} groups {counts}, {time.monotonic() - start:.1f} s",
                flush=True,
            )
    require(
        len(direct) == 8 and all(n == plan.COUNT // 4 for n in counts.values()),
        "coverage",
    )
    m.finish(
        receipt,
        plan.RAW,
        geometry=0.0,
        vector_sha256=m.vector_hash().hexdigest(),
        prompts=plan.COUNT,
        rows=counts,
        direct=direct,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
