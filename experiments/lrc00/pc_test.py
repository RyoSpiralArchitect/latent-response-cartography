"""Exploratory held-out causal readout of the largest variance direction."""

import torch as t
from torch.nn.functional import normalize as unit

# Reuse pilot.py functions without executing its main loop.
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot as P

m = P.model(143000)
net = m.gpt_neox
E = net.embed_in.weight
R = E[2:50277].norm(dim=1).median()


def random(seed):
    return unit(t.randn(64, 512, generator=t.Generator().manual_seed(seed))) * R


fit = random(20261218)
ids = t.randperm(50275, generator=t.Generator().manual_seed(9201))[:64] + 2
test = t.cat([random(20261219), E[ids]])


def run(x):
    return m(inputs_embeds=x[:, None, :], use_cache=False).logits[:, 0].softmax(-1)


def observe(x):
    states = []
    hs = [
        layer.register_forward_hook(lambda m, a, y: states.append(y[:, 0].clone()))
        for layer in net.layers
    ]
    p = run(x)
    for h in hs:
        h.remove()
    return states, p


train, _ = observe(fit)
held, baseline = observe(test)
rows = []
for j, (h, y) in enumerate(zip(train, held)):
    mu = h.mean(0)
    _, s, V = t.linalg.svd((h - mu).double(), full_matrices=False)
    v = V[0].float()
    # Decompose around the training mean. No refitting on either evaluation set.
    diff = y - mu
    pc = (diff @ v)[:, None] * v
    for how, patched in [
        ("remove1", y - pc),
        ("keep1", mu + pc),
        ("mean", mu.expand_as(y)),
        ("identity", y),
    ]:

        def hook(mod, a, out):
            return patched[:, None, :].contiguous()

        handle = net.layers[j].register_forward_hook(hook)
        p = run(test)
        handle.remove()
        js = P.js(p, baseline)
        if how == "identity":
            assert js.max() < 1e-8
        for i in range(len(test)):
            rows.append(
                dict(
                    layer=j + 1,
                    mode=how,
                    family="iso_new" if i < 64 else "token_new",
                    i=i % 64,
                    token="" if i < 64 else int(ids[i - 64]),
                    train_fraction=float(s[0] ** 2 / (s @ s)),
                    axis=int(v.abs().argmax()),
                    axis_mass=float(v.square().max()),
                    dev2=float(diff[i] @ diff[i]),
                    pc2=float(pc[i] @ pc[i]),
                    js=float(js[i]),
                    same_top=int(p[i].argmax() == baseline[i].argmax()),
                )
            )
P.save("pc_test.csv", rows)
