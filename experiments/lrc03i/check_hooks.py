"""Exercise the acquisition path on a tiny random model, without a checkpoint."""

import csv
import io
import sys
from pathlib import Path

import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
import intervene as run
from pairs import PANELS, HEADER, batches, base, gap, spans, require


@torch.inference_mode()
def check():
    torch.set_num_threads(2)
    torch.manual_seed(65)
    cfg = GPTNeoXConfig(
        hidden_size=32,
        num_hidden_layers=6,
        num_attention_heads=4,
        intermediate_size=64,
        vocab_size=50304,
        rotary_pct=0.25,
        attn_implementation="eager",
        tie_word_embeddings=False,
        use_parallel_residual=True,
    )
    model = GPTNeoXForCausalLM(cfg).double().eval()
    seen = set()
    direct, controls = [], []
    for batch in batches(gap.manifest(), spans.manifest()):
        panel, x, y, rows = batch
        if panel in seen:
            continue
        seen.add(panel)
        stream = io.StringIO()
        out = csv.writer(stream)
        out.writerow(HEADER)
        n = run.run_batch(model, batch, out, direct, controls)
        require(n == (0 if panel == "before" else 400), "rows")
        if n:
            # Independent, uncached one-way replacement. Infer position(s) from IDs.
            sample = list(csv.DictReader(io.StringIO(stream.getvalue())))
            for label, donor in (("a", "b"), ("d6", "d2")):
                ix = base.QUERIES.index(label)
                a = rows[ix][1]
                b = rows[base.QUERIES.index(donor)][1]
                (k,) = [
                    i
                    for i, (left, right) in enumerate(zip(a, b, strict=True))
                    if left != right
                ]
                rec = sample[160 + ix]
                require(rec["query"] == label and rec["block"] == "3", "table order")
                for name, positions in (
                    ("K", [k]),
                    ("G", list(range(k + 1, len(a) - 1))),
                    ("T", [-1]),
                ):

                    def swap(module, args, value):
                        copy = value.clone()
                        copy[0, positions] = value[1, positions]
                        return copy

                    h = model.gpt_neox.layers[2].register_forward_hook(swap)
                    try:
                        z = model(
                            input_ids=torch.tensor([a, b]), use_cache=False
                        ).logits[0, -1]
                    finally:
                        h.remove()
                    require(
                        abs(float(rec[name + "_lo"]) - (z[x] - z[y]).item()) < 1e-10,
                        "independent logits",
                    )
                    require(
                        int(rec[name + "_top"]) == z.argmax().item(),
                        "independent winner",
                    )
        if len(seen) == 5:
            break
    require(
        seen == set(PANELS) | {"before"} and len(direct) == 9 and len(controls) == 5,
        "panels",
    )
    print(
        "Random model: all five layouts. Largest control error",
        max(r["max_abs_logit_error"] for r in direct + controls),
    )


if __name__ == "__main__":
    check()
