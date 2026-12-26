"""Independent, uncached checks on whole sequences with direct hooks at the intervention site."""

import sys
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import circuit05 as c
from schema05 import p, require


def full(model, x, axis, r, which=None, mode=None):
    """Treat the rows as one or more groups of four ordered vertices."""
    net = model.gpt_neox
    block = net.layers[2]
    visits = []
    handles = []
    if which:
        # Explicit partner table instead of the acquisition code's bit flips.
        order = {"u": [1, 0, 3, 2], "w": [3, 2, 1, 0]}[which]
        peer = t.tensor([j + k for j in range(0, len(x), 4) for k in order])

    def head(mod, args):
        (attn,) = args
        visits.append("head")
        a = attn.clone().reshape(len(x), x.size(1), 8, -1)
        j = int(mode[1])
        a[:, -1, j] = a[peer, -1, j]
        return (a.flatten(2),)

    def state(mod, args, out):
        visits.append("state")
        if mode == "everywhere":
            return out[peer]
        y = out.clone()
        a = out[:, -1]
        b = a[peer]
        delta = b - a
        alpha = t.sum(axis * delta, dim=-1, keepdim=True)
        other = delta - alpha * axis
        if mode == "full":
            y[:, -1] = b
        elif mode == "pc":
            y[:, -1] = a + alpha * axis
        elif mode == "random":
            y[:, -1] = a + alpha * r
        elif mode == "aligned":
            y[:, -1] = a + other * (
                alpha.abs() / t.linalg.vector_norm(other, dim=1, keepdim=True)
            )
        elif mode == "rest":
            y[:, -1] = b - alpha * axis
        else:
            raise ValueError(mode)
        return y

    if mode is not None:
        if mode in ("h2", "h7"):
            handles.append(block.attention.dense.register_forward_pre_hook(head))
        else:
            handles.append(block.register_forward_hook(state))
    try:
        y = net(inputs_embeds=x, use_cache=False)
        z = model.embed_out(y.last_hidden_state[:, -1])
    finally:
        for h in handles:
            h.remove()
    require(len(visits) == len(handles), "direct calls")
    return z


class Reference:
    def __init__(self, model, stem, tail, axis, r, index, logits):
        self.model = model
        self.axis = axis
        self.r = r
        self.errors = []
        if stem is None:
            rows = t.arange(8)
            x = tail
        else:
            rows = t.arange(16 * index, 16 * index + 16)
            x = t.cat((stem[index : index + 1].expand(16, -1, -1), tail[rows]), dim=1)
        self.errors.append(c.compare(logits[rows], full(model, x, axis, r)))
        selected = t.arange(len(rows)) % 8 < 4
        self.selection = rows[selected]
        self.keys = 4 * index * (1 if stem is None else 2) + t.arange(
            len(self.selection)
        )
        self.x = x[selected]
        for a in p.AXES:
            other = c.partners(self.selection, a)
            z = full(model, self.x, axis, r, a, "everywhere")
            self.errors.append(c.compare(z, logits[other]))

    def check(self, axis, mode, z):
        other = full(self.model, self.x, self.axis, self.r, axis, mode)
        self.errors.append(c.compare(z[self.keys], other))
