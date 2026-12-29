"""Do not load a trained checkpoint. Check point placement and the shared-prefix path."""

import sys
from pathlib import Path

import torch as t
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure06 as run
from measure06 import h, m, p, s, require


def random_model(width=64):
    t.manual_seed(606)
    t.set_num_threads(2 if width == 64 else 8)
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
    return GPTNeoXForCausalLM(cfg).double().eval()


@t.inference_mode()
def check():
    model = random_model()
    x, anc, err = m.square(m.d.SEED, 1, h.STEPS, 64)
    rows, solo = m.solo(model, x, h.STEPS, 0, True)
    require(len(rows) == 12, "solo")
    fr = p.frame(h.manifest(), 0, 0)
    errors = []
    for group in s.GROUPS:
        values, e = run.batch(model, fr, group, x, anc, len(errors) % 4)
        errors.append(e)
        require(
            len(values) == 96
            and all((v[3] == "") == (group[0][1] != "map") for v in values),
            "rows",
        )
    # Independent composition by copying one continuous vector into each position.
    example = p.templates(fr, *s.GROUPS[-1][-1])
    q, k, v = 4, 5, 3
    ending = h.suffix(fr, q, k, v)
    ids = t.tensor(example + ending)
    full = model.gpt_neox.embed_in(ids.clamp(min=0))
    for j, key in enumerate(example):
        if key < 0:
            full[j] = anc[-5 - key]
    full[p.STEM + 4 - q] = x[11]
    z = model(inputs_embeds=full[None], use_cache=False).logits[0, -1]
    a, b = fr["names"][:2]
    require(
        abs(values[-1][0] - float(z[a] - z[b])) < 1e-8
        and values[-1][1] == int(z.argmax()),
        "prompt mismatch",
    )
    print(
        "untrained",
        len(errors),
        "batches, geometry",
        err,
        "logits",
        max(errors + [solo]),
    )


if __name__ == "__main__":
    check()
