"""LRC-00-B solo stage. Block 3 exchange on a single token, following LRC-00's swap.py.

Run from a copy under runs/ next to pilot.py, context.py, hashes.txt, 143000.safetensors,
confirm_ids.csv and lrc00/*.csv. Measures the endpoint (t = 1) of both components for every
pair, first in FP32 and then in FP64. See protocol.md for the word judgement built on it.
Three threads and 32 pairs per forward pass, as pilot.py and swap.py set them.
"""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch as t
from torch.nn.functional import normalize as unit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot as P
import context as C
import freeze
from freeze import BATCH


def measure(m, pairs, stage, precision):
    net = m.gpt_neox
    E = net.embed_in.weight
    R = E[2:50277].norm(dim=1).median()
    # Random numbers are drawn in FP32 and cast, as in swap.py.
    fit = (
        unit(t.randn(64, 512, generator=t.Generator().manual_seed(20261218))).to(E.dtype)
        * R
    )

    def call(x, patch=None):
        state = []

        def hook(mod, a, out):
            state.append(out[:, -1].clone())
            if patch is not None:
                out = out.clone()
                out[:, -1] = patch
                return out

        handle = net.layers[2].register_forward_hook(hook)
        logits = m(inputs_embeds=x, use_cache=False).logits[:, -1]
        handle.remove()
        return state[0], logits

    train, _ = call(fit[:, None])
    _, s, V = t.linalg.svd((train - train.mean(0)).double(), full_matrices=False)
    v = V[0].to(E.dtype)
    rows, checks = [], []
    for offset in range(0, len(pairs), BATCH):
        chunk = pairs[offset : offset + BATCH]
        n = len(chunk)
        x = E[t.tensor([p[0] for p in chunk] + [p[1] for p in chunk]), None]
        h, logit = call(x)
        p = logit.softmax(-1)
        A, B = h.chunk(2)
        pa, pb = p.chunk(2)
        diff = B - A
        pc = (diff @ v)[:, None] * v
        # Swapping the entire state must give the other token's output.
        _, reverse = call(x, t.cat((B, A)))
        checks.append(
            dict(
                stage=stage,
                precision=precision,
                batch=offset // BATCH,
                reverse_max_abs=float((reverse.softmax(-1) - p.roll(n, 0)).abs().max()),
            )
        )
        _, moved = call(x, t.cat((A + pc, A + (diff - pc))))
        cols = dict(
            ratio=pc.square().sum(1) / diff.square().sum(1),
            d_norm=diff.norm(dim=1),
            js_ab=P.js(pa, pb),
            entropy_a=C.entropy(pa),
            entropy_b=C.entropy(pb),
            top_a=pa.argmax(-1),
            top_b=pb.argmax(-1),
        )
        index = t.arange(n)
        for mode, z in zip(["pc1", "rest"], moved.chunk(2)):
            q = z.softmax(-1)
            top = q.argmax(-1)
            each = dict(
                cols,
                js_a=P.js(pa, q),
                js_b=P.js(pb, q),
                top=top,
                # log p_M(top of M) - log p_M(top of the endpoint), from the logits
                margin_a=z[index, top] - z[index, cols["top_a"]],
                margin_b=z[index, top] - z[index, cols["top_b"]],
            )
            each = {key: x.tolist() for key, x in each.items()}
            for i in range(n):
                rows.append(
                    dict(
                        stage=stage,
                        precision=precision,
                        pair=offset + i,
                        a=chunk[i][0],
                        b=chunk[i][1],
                        mode=mode,
                        **{key: x[i] for key, x in each.items()},
                    )
                )
    return rows, checks, float(s[0] ** 2 / (s @ s))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["explore", "confirm", "smoke"], required=True)
    stage = parser.parse_args().stage
    freeze.authorize("solo", stage, t.get_num_threads())
    start = time.time()
    explore_pairs, used = C.lrc00_ids()
    held_out = C.confirm_pairs(used)
    pairs = (held_out if stage == "confirm" else explore_pairs)[: freeze.PAIRS[stage]]
    assert len(pairs) == freeze.PAIRS[stage]
    rows, checks, axis = [], [], {}
    for precision in (32, 64):
        m = P.model(143000)
        if precision == 64:
            m = m.double()
        new, check, axis[precision] = measure(m, pairs, stage, precision)
        rows += new
        checks += check
        print(
            precision,
            f"reverse max {max(c['reverse_max_abs'] for c in check):.1e}",
            round(time.time() - start, 1),
            flush=True,
        )
    P.save(f"{stage}_solo.csv", rows)
    P.save(f"{stage}_solo_checks.csv", checks)
    meta = dict(
        stage=stage,
        commit=os.environ.get("LRC_COMMIT", ""),
        dirty_files=os.environ.get("LRC_DIRTY", ""),
        python=platform.python_version(),
        platform=platform.platform(),
        torch=t.__version__,
        threads=t.get_num_threads(),
        pairs=len(pairs),
        axis_explained_fp32=axis[32],
        axis_explained_fp64=axis[64],
        seconds=round(time.time() - start, 1),
    )
    (P.out / f"{stage}_solo_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))
    # The tables are kept either way. A failed check ends the run here, before the context
    # stage measures anything.
    freeze.solo_checks(P.out / f"{stage}_solo_checks.csv", len(pairs), stage)
    freeze.done("solo", stage)


if __name__ == "__main__":
    main()
