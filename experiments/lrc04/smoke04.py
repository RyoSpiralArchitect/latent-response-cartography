"""No checkpoint. Check all hook routes and the query-key K,V site separately."""

import csv
import io
import sys
from pathlib import Path
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure04 as run
from measure04 import r, l, require, prev, swaps


def alternative(model, ids, q, h):
    """Replace the post-2 key, then return only the effect via head h at the last token."""
    layer = model.gpt_neox.layers[2]
    memo = {}
    peer = swaps.peers("far")

    def capture(module, args):
        memo["attn"] = args[0].clone()

    def before(module, args, y):
        out = y.clone()
        out[:, -q - 2] = y[peer, -q - 2]
        return out

    def isolated(module, args):
        out = memo["attn"].clone()
        s = slice(8 * h, 8 * (h + 1))
        out[:, -1, s] = args[0][:, -1, s]
        return (out,)

    def capture_end(module, args, y):
        memo["last"] = y[:, -1].clone()

    def final(module, args, y):
        out = y.clone()
        out[:, -1] = memo["last"]
        return out

    def execute(handles):
        try:
            return prev.read(model, ids, tail=6, full=True)
        finally:
            for a in handles:
                a.remove()

    execute([layer.attention.dense.register_forward_pre_hook(capture)])
    execute(
        [
            model.gpt_neox.layers[1].register_forward_hook(before),
            layer.attention.dense.register_forward_pre_hook(isolated),
            layer.register_forward_hook(capture_end),
        ]
    )
    return execute([layer.register_forward_hook(final)])


@torch.inference_mode()
def check():
    torch.set_num_threads(2)
    torch.manual_seed(2704)
    cfg = GPTNeoXConfig(
        hidden_size=64,
        num_hidden_layers=6,
        num_attention_heads=8,
        intermediate_size=128,
        vocab_size=50304,
        rotary_pct=0.25,
        attn_implementation="eager",
        tie_word_embeddings=False,
        use_parallel_residual=True,
    )
    model = GPTNeoXForCausalLM(cfg).double().eval()
    plan = l.manifest()
    direct, controls = [], []
    worst = 0
    for ident, pair, seqs in l.batches(plan):
        k, family, *cell = ident
        if k > 0:
            break
        if family != "byte" or not r.direct(k, cell):
            continue
        buf = io.StringIO()
        run.measure_batch(model, (ident, pair, seqs), csv.writer(buf), direct, controls)
        lines = list(csv.reader(io.StringIO(buf.getvalue())))
        require(
            len(lines) == 80 and all(len(row) == len(r.HEADER) for row in lines),
            "writer shape",
        )
        q = cell[1]
        ids = torch.tensor(seqs)
        if tuple(cell) in (l.canonical(1, 1), l.canonical(4, 4)):
            refs, full = {}, {}
            for mode in r.MODES:
                a = run.read(model, ids, q, mode, refs)
                b = run.read(model, ids, q, mode, full, full=True)
                worst = max(worst, prev.compare(a, b))
                if mode == "clean":
                    clean = a
                if mode.startswith("kv"):
                    other = alternative(model, ids, q, int(mode[-1]))
                    worst = max(worst, prev.compare(a, other))
                if mode in ("soft", "shift"):
                    require(not torch.equal(a, clean), "control was not applied")
    require(len(direct) == 56 and len(controls) == 6, "smoke coverage")
    print(
        "Random model. All routes, alternative KV transplant and direct controls passed.",
        max([worst] + [d[-1] for d in direct]),
    )


if __name__ == "__main__":
    check()
