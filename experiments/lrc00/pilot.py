"""LRC-00 pilot. Run from this directory. Standard, non-deduped Pythia-70m."""

import csv
import hashlib
import math
import time
from pathlib import Path
import torch as t
from torch.nn.functional import normalize as unit
from safetensors.torch import load_file
from transformers import GPTNeoXForCausalLM, GPTNeoXConfig

t.set_num_threads(3)
t.set_grad_enabled(False)
n = 64
out = Path("data")
hashes = dict(line.split() for line in Path("hashes.txt").read_text().splitlines())


def model(step):
    path = Path(f"{step}.safetensors")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != hashes["step" + str(step)]:
            raise ValueError(f"Checkpoint hash mismatch for {path}")
    cfg = GPTNeoXConfig(
        hidden_size=512,
        num_hidden_layers=6,
        num_attention_heads=8,
        intermediate_size=2048,
        rotary_pct=0.25,
        rotary_emb_base=10000,
        vocab_size=50304,
        use_parallel_residual=True,
        tie_word_embeddings=False,
        bos_token_id=0,
        eos_token_id=0,
        layer_norm_eps=1e-5,
        hidden_act="gelu",
        max_position_embeddings=2048,
        attn_implementation="eager",
    )
    m = GPTNeoXForCausalLM(cfg)
    m.load_state_dict(load_file(str(path)), strict=True)
    return m.eval()


def save(name, rows):
    out.mkdir(exist_ok=True)
    with (out / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def norm(x):
    return x.norm(dim=-1)


def js(p, q):
    # Avoid near-zero cancellation. Measure in nats.
    a, b = p.double(), q.double()
    m = (a + b) / 2
    return (
        ((t.special.xlogy(a, a) + t.special.xlogy(b, b)) * 0.5 - t.special.xlogy(m, m))
        .sum(-1)
        .clamp_min(0)
    )


def geom(x):
    x = x.double()
    mu = x.mean(0)
    y = x - mu
    g = y @ y.T
    total = g.trace()
    pr = float(total**2 / (g * g).sum()) if total > 1e-16 else ""
    z = unit(x)
    cos = (
        float(((z.sum(0) ** 2).sum() - (z * z).sum()) / (len(x) * (len(x) - 1)))
        if norm(x).min() > 0
        else ""
    )
    return dict(
        mean_norm=float(norm(mu)),
        spread_rms=float((total / len(x)).sqrt()),
        centered_pr=pr,
        mean_cos=cos,
    )


def run(step):
    start = time.time()
    m = model(step)
    net = m.gpt_neox
    E = net.embed_in.weight
    # Valid tokenizer IDs 0..50276. Exclude specials and padding from sampled controls.
    base = E[2:50277]
    R = norm(base).median().item()
    g = t.Generator().manual_seed(20261218)
    z = t.randn(n, 512, generator=g)
    ids = t.randperm(len(base), generator=g)[:n] + 2
    tok = E[ids]
    centered = base - base.mean(0)
    L = t.linalg.cholesky(centered.T @ centered / (len(base) - 1) + 1e-9 * t.eye(512))
    dirs = dict(iso=unit(z), cov=unit(z @ L.T), token=unit(tok))
    tangent = t.randn(2, n, 512, generator=g)
    rows, layer_rows, checks = [], [], []
    attention, mlp, states = [], [], []

    def capture(buf):
        def hook(mod, inp, y):
            buf.append(y[:, -1].clone())

        return hook

    for layer in net.layers:
        layer.post_attention_dropout.register_forward_hook(capture(attention))
        layer.post_mlp_dropout.register_forward_hook(capture(mlp))
        layer.register_forward_hook(capture(states))

    def forward(x, cond):
        attention.clear()
        mlp.clear()
        states.clear()
        seq = x[:, None, :]
        mask = None
        pos = [0]
        if cond != "solo":
            seq = t.cat((E[0].expand(len(x), 1, -1), seq), dim=1)
            pos = [0, 0 if cond == "same" else 1]
            # Repeated positions may trigger document packing: specify attention explicitly.
            mask = (
                t.tensor([[0.0, -t.inf], [-t.inf if cond == "masked" else 0.0, 0.0]])
                .view(1, 1, 2, 2)
                .expand(len(x), 1, 2, 2)
            )
        h = net(
            inputs_embeds=seq,
            position_ids=t.tensor([pos]),
            attention_mask=mask,
            use_cache=False,
        ).last_hidden_state[:, -1]
        return h, t.stack(states), t.stack(attention), t.stack(mlp)

    def read(h):
        return m.embed_out(h).softmax(-1)

    def trial(family, r, x):
        key = dict(step=step, R=R, family=family, r=r)
        p0 = read(net.final_layer_norm(x))
        top0 = p0.topk(10).indices
        conds = ["solo", "bos", "same"] if family == "iso" else ["solo", "bos"]
        preds = {}
        rec = {}
        for cond in conds:
            h, H, A, M = forward(x, cond)
            if cond == "solo":
                Hs, As, Ms = H, A, M
            p = read(h)
            preds[cond] = p
            top = p.topk(10).indices
            D = H - t.cat([x[None], H[:-1]])
            assert (D - A - M).abs().max() < 1e-3 + x.abs().max() * 1e-6
            if cond != "solo":
                assert (M[0] - Ms[0]).abs().max() < 1e-4
            for j in range(len(H)):
                layer_rows.append(
                    dict(
                        **key,
                        condition=cond,
                        layer=j + 1,
                        **geom(H[j]),
                        attn=float(norm(A[j]).mean()),
                        mlp=float(norm(M[j]).mean()),
                        attn_diff_solo=float(norm(A[j] - As[j]).mean()),
                        mlp_diff_solo=float(norm(M[j] - Ms[j]).mean()),
                        delta=float(norm(D[j]).mean()),
                    )
                )
            rec[cond] = dict(
                input_norm=norm(x),
                net_shift=norm(H[-1] - x),
                path=norm(D).sum(0),
                entropy=-t.special.xlogy(p, p).sum(1),
                js0=js(p, p0),
                overlap10=(top[:, :, None] == top0[:, None, :])
                .any(-1)
                .float()
                .mean(-1),
                top1=top[:, 0],
                top1_0=top0[:, 0],
                peak=p.max(1).values,
                js_solo=js(p, preds["solo"]),
            )
            if family == "iso" and r != 0 and cond != "same":
                v = dirs["iso"]
                for j, u in enumerate(tangent):
                    u = unit(u - (u * v).sum(-1, keepdim=True) * v)
                    for eps in [0.01, 0.005] if j == 0 else [0.01]:
                        pair = t.cat(
                            [
                                x * math.cos(eps) + sign * R * r * u * math.sin(eps)
                                for sign in [1, -1]
                            ]
                        )
                        hp, hm = forward(pair, cond)[0].chunk(2)
                        speed = norm(hp - hm) / (2 * eps)
                        rec[cond][f"angular_{j}_{eps}"] = speed
                        rec[cond][f"arc_{j}_{eps}"] = speed / (R * r)
        if family == "iso":
            assert norm(A[0] - As[0]).mean() > 1e-6
            masked = forward(x, "masked")[1]
            err = (masked - Hs).abs().max().item()
            checks.append(dict(step=step, r=r, masked_max_abs=err))
            assert err < 0.002 + x.abs().max().item() * 1e-6, err
            rec["same"]["js_bos"] = js(preds["same"], preds["bos"])
        for cond, col in rec.items():
            arrays = {k: a.tolist() for k, a in col.items()}
            for i in range(n):
                rows.append(
                    dict(
                        **key,
                        condition=cond,
                        i=i,
                        token=int(ids[i]) if family.startswith("token") else "",
                        **{k: a[i] for k, a in arrays.items()},
                    )
                )

    trial("token_native", "native", tok)
    for r in [0, 0.01, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000, 3000, 10000]:
        for fam, v in dirs.items():
            if r == 0 and fam != "iso":
                continue
            trial(fam, r, v * (r * R))
        print(step, r, round(time.time() - start, 1), flush=True)
    fields = dict.fromkeys(k for row in rows for k in row)
    save(f"{step}_paired.csv", [{**fields, **row} for row in rows])
    save(f"{step}_layers.csv", layer_rows)
    save(f"{step}_checks.csv", checks)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("steps", type=int, nargs="+")
    for step in parser.parse_args().steps:
        run(step)
