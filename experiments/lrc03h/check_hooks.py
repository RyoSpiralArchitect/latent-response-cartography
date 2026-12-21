"""No checkpoint. Check attention hooks against uncached and residual-level swaps."""

import sys
from pathlib import Path

import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heads
import swaps
from heads import require
from swaps import prev


@torch.inference_mode()
def check():
    torch.set_num_threads(2)
    torch.manual_seed(143)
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
    layouts = heads.plans()
    worst = 0
    for panel in heads.PANELS:
        x, y, rows = next(heads.batches(panel, layouts[panel]))
        ids = torch.tensor([seq for _, seq in rows])
        ref, full = {}, {}
        h = 5
        for mode in heads.stages(panel):
            z = swaps.read(model, ids, panel, mode, h, ref)
            if mode == "clean":
                clean = z
                # Check that observing the softmax dtype preserves the default.
                worst = max(worst, prev.compare(z, prev.read(model, ids, tail=6)))
            if mode == "h5":
                target = z
            if mode == "soft64":
                require((z - clean).abs().max().item() > 0, "precision sensitivity")
                continue
            if mode == "h_soft64":
                continue
            other = swaps.read(model, ids, panel, mode, h, full, full=True)
            worst = max(worst, prev.compare(z, other))
            if mode == "key_kv":
                source = z
        peer = swaps.peers(panel)
        whole = swaps.read(model, ids, panel, "all_positions", h, ref)
        worst = max(worst, prev.compare(whole, clean[peer]))
        if panel == "near":
            continue
        matched = swaps.read(model, ids, panel, "source_all", h, ref)
        worst = max(worst, prev.compare(matched, target))
        # Alternative route to the same hybrid: replace the entire input
        # of block three at the actual differing token and isolate head h.
        layer = model.gpt_neox.layers[2]
        states = {}

        def before(module, args, y):
            copy = y.clone()
            copy[:, 80] = y[:, 80].index_select(0, peer)
            return copy

        def isolate(module, args):
            (curr,) = args
            original = full["attention"].clone()
            original[:, -1, 8 * h : 8 * (h + 1)] = curr[:, -1, 8 * h : 8 * (h + 1)]
            states["called"] = True
            return (original,)

        def restore(module, args, y):
            # Layer 3 MLP + residual at key can still differ. The final state is
            # inserted into the clean layer output in a second pass.
            states["end"] = y[:, -1].clone()

        handles = [
            model.gpt_neox.layers[1].register_forward_hook(before),
            layer.attention.dense.register_forward_pre_hook(isolate),
            layer.register_forward_hook(restore),
        ]
        try:
            prev.read(model, ids, tail=6, full=True)
        finally:
            for handle in handles:
                handle.remove()

        def finish(module, args, y):
            out = y.clone()
            out[:, -1] = states["end"]
            return out

        hook = layer.register_forward_hook(finish)
        try:
            z = prev.read(model, ids, tail=6, full=True)
        finally:
            hook.remove()
        require(states["called"], "isolation route")
        worst = max(worst, prev.compare(z, source))
    print(
        "Random model: three panels, source equivalence and softmax paths. Largest error",
        worst,
    )


if __name__ == "__main__":
    check()
