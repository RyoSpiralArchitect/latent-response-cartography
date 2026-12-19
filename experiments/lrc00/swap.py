"""Exploratory layer 3 paired exchange, Pythia-70M step143000, solo and BOS."""

import sys
from pathlib import Path
import torch as t
from torch.nn.functional import normalize as unit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot as P
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--double", action="store_true", help="Recompute endpoints using double precision"
)
double = parser.parse_args().double
m = P.model(143000)
if double:
    m = m.double()
net = m.gpt_neox
E = net.embed_in.weight
R = E[2:50277].norm(dim=1).median()
fit = (
    unit(t.randn(64, 512, generator=t.Generator().manual_seed(20261218))).to(E.dtype)
    * R
)
# No token used in the two smaller runs is eligible here.
omit = set()
for seed, skip in [(20261218, True), (9201, False)]:
    g = t.Generator().manual_seed(seed)
    if skip:
        t.randn(64, 512, generator=g)
    omit.update((t.randperm(50275, generator=g)[:64] + 2).tolist())
ids = t.tensor(
    [
        i
        for i in (
            t.randperm(50275, generator=t.Generator().manual_seed(5566)) + 2
        ).tolist()
        if i not in omit
    ][:512]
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
    p = m(inputs_embeds=x, use_cache=False).logits[:, -1].softmax(-1)
    handle.remove()
    return state[0], p


train, _ = call(fit[:, None])
_, s, V = t.linalg.svd((train - train.mean(0)).double(), full_matrices=False)
v = V[0].to(E.dtype)
rows = []
for cond in ["solo", "bos"]:
    for offset in range(0, 512, 64):
        x = E[ids[offset : offset + 64], None]
        if cond == "bos":
            x = t.cat((E[0].expand(64, 1, -1), x), dim=1)
        h, p = call(x)
        A, B = h.chunk(2)
        pa, pb = p.chunk(2)
        diff = B - A
        pc = (diff @ v)[:, None] * v
        # Both endpoints have the same possible prefix. Swapping the entire state must give the donor output.
        _, reverse = call(x, t.cat((B, A)))
        err = (reverse - p.roll(32, 0)).abs().max().item()
        print(cond, offset, err, P.js(reverse, p.roll(32, 0)).max().item(), flush=True)
        between = P.js(pa, pb)
        for k in [0, 8] if double else range(9):
            u = k / 8
            _, pred = call(x, t.cat((A + u * pc, A + u * (diff - pc))))
            for mode, q in zip(["pc1", "rest"], pred.chunk(2)):
                da, db = P.js(pa, q), P.js(pb, q)
                for i in range(32):
                    rows.append(
                        dict(
                            condition=cond,
                            pair=offset // 2 + i,
                            a=int(ids[offset + i]),
                            b=int(ids[offset + i + 32]),
                            mode=mode,
                            t=u,
                            ratio=float(pc[i].square().sum() / diff[i].square().sum()),
                            js_ab=float(between[i]),
                            js_a=float(da[i]),
                            js_b=float(db[i]),
                            top_a=int(pa[i].argmax()),
                            top_b=int(pb[i].argmax()),
                            top=int(q[i].argmax()),
                        )
                    )
P.save("double.csv" if double else "swap.csv", rows)
