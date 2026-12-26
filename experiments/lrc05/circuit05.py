"""Evaluate the full model once, then vary only the final state above block three."""

import math
import sys
from pathlib import Path

import torch as t
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import schema05 as s
from schema05 import p, require


def fit_axis(net):
    table = net.embed_in.weight
    radius = table[2:50277].norm(dim=1).median()
    g = t.Generator().manual_seed(20261218)
    samples = (
        F.normalize(t.randn(64, table.shape[-1], generator=g, dtype=t.float32)).double()
        * radius
    )
    trace = []

    def capture(mod, args, y):
        trace.append(y[:, -1].clone())

    handle = net.layers[2].register_forward_hook(capture)
    try:
        net(inputs_embeds=samples[:, None], use_cache=False)
    finally:
        handle.remove()
    (train,) = trace
    _, values, basis = t.linalg.svd(train - train.mean(0), full_matrices=False)
    # PC projection ignores SVD sign, but the signed equal-length random control does not.
    axis = basis[0]
    if axis[axis.abs().argmax()] < 0:
        axis = -axis
    return float(radius), axis, float(values[0].square() / (values @ values))


def plane(index, radius, axis):
    g = t.Generator().manual_seed(p.SEED + 1000 + index)
    noise = t.randn(4, len(axis), dtype=t.float64, generator=g)
    basis = []
    for row in noise[:3]:
        z = row.clone()
        for e in basis:
            z -= e * (e @ z)
        basis.append(z / z.norm())
    v, u, w = basis
    r = noise[3] - (noise[3] @ axis) * axis
    r = r / r.norm()
    points = t.stack(
        [
            radius
            * (v / math.sqrt(2) + (a * u + b * w) / (2 if j < 4 else math.sqrt(2)))
            for j, (a, b) in enumerate(p.POINTS)
        ]
    )
    errors = [abs(float(r @ axis)), abs(float(r @ r) - 1), abs(float(axis @ axis) - 1)]
    errors.extend((points.norm(dim=1) / radius - 1).abs().tolist())
    for _, i, j in p.EDGES:
        errors.append(abs(float((points[i] - points[j]).norm()) / radius - 1))
    mat = t.stack(basis)
    errors.append(float((mat @ mat.T - t.eye(3)).abs().amax()))
    require(max(errors) < 1e-11, "geometry")
    return points, r, max(errors)


def embed(net, ids, points):
    return t.where(
        (ids < 0)[..., None],
        points[(-ids - 1).clamp(min=0)],
        net.embed_in(ids.clamp(min=0)),
    )


def inputs(net, frame, group, points):
    before = t.tensor([p.templates(frame, *cell) for cell in group])
    ending = t.tensor([p.suffix(frame, q, v) for q, v in s.QUERIES])
    return embed(net, before, points), embed(net, ending.repeat(len(group), 1), points)


def solo_input(net, bos, points):
    if not bos:
        return points[:, None, :]
    return t.cat(
        [net.embed_in(t.zeros(len(points), 1, dtype=t.long)), points[:, None, :]], dim=1
    )


def capture(model, stem, tail):
    net = model.gpt_neox
    cache = None
    if stem is not None:
        cache = net(inputs_embeds=stem, use_cache=True).past_key_values
        require(
            cache.get_seq_length() == p.STEM and tail.shape[0] == 16 * len(stem),
            "prefix",
        )
        cache.batch_repeat_interleave(16)
    # Keep the query length identical in the clean final step and its replay.
    # This avoids switching matrix shapes across the FP32 attention normalizer.
    if tail.size(1) > 1:
        cache = net(
            inputs_embeds=tail[:, :-1], past_key_values=cache, use_cache=True
        ).past_key_values
        tail = tail[:, -1:]
    layer = net.layers[2]
    taps = []

    def dense(mod, args):
        taps.append(args[0][:, -1].contiguous())

    def post(mod, args, out):
        taps.append(out[:, -1].contiguous())

    h = layer.attention.dense.register_forward_pre_hook(dense)
    k = layer.register_forward_hook(post)
    try:
        y = net(inputs_embeds=tail, past_key_values=cache, use_cache=True)
    finally:
        h.remove()
        k.remove()
    z = model.embed_out(y.last_hidden_state[:, -1])
    pre, state = taps
    require(
        state.shape == pre.shape == tail[:, -1].shape and state.dtype == t.float64,
        "block 3",
    )
    return z, pre, state, y.past_key_values


class Past:
    """Supply original keys and values strictly before the final position, without mutation."""

    def __init__(self, cache, rows):
        self.cache = cache
        self.rows = rows
        self.length = cache.get_seq_length()
        self.seen = []

    def update(self, k, v, layer):
        self.seen.append(layer)
        old = self.cache.layers[layer]
        require(
            k.shape == v.shape and k.size(2) == 1 and old.keys.size(2) == self.length,
            "cache structure",
        )

        def join(history, current):
            if self.length == 1:
                return current
            prev = history[:, :, :-1, :].index_select(0, self.rows)
            return t.cat([prev, current], dim=2)

        return join(old.keys, k), join(old.values, v)


def finish(model, h, cache, rows):
    """Only the final query must be recomputed. It has no future positions to mask."""
    net = model.gpt_neox
    past = Past(cache, rows)
    pos = t.tensor([[past.length - 1]])
    x = h.unsqueeze(1)
    trig = net.rotary_emb(x, position_ids=pos)
    for layer in net.layers[3:]:
        x = layer(
            x,
            attention_mask=None,
            position_ids=pos,
            layer_past=past,
            use_cache=True,
            position_embeddings=trig,
        )
    require(past.seen == [3, 4, 5], "upper blocks")
    return model.embed_out(net.final_layer_norm(x[:, 0]))


def partners(rows, a):
    return t.tensor([8 * (i // 8) + p.peer(i % 8, a) for i in rows.tolist()])


def interventions(model, state, pre, rows, other, axis, random):
    """The parallel residual makes a single-head replacement a linear update before layer 4."""
    layer = model.gpt_neox.layers[2]
    require(layer.use_parallel_residual and layer.training is False, "parallel eval")
    x = state[rows]
    delta = state[other] - x
    c = (delta @ axis)[:, None]
    pc = c * axis
    perp = delta - pc
    distance = delta.norm(dim=1)
    require(
        float(distance.min()) > 0 and float(perp.norm(dim=1).min()) > 0,
        "degenerate move",
    )
    shifts = dict(
        pc=pc,
        random=c * random,
        aligned=c.abs() * F.normalize(perp),
        rest=perp,
        full=delta,
    )
    w = layer.attention.dense.weight
    width = w.shape[1] // 8
    for j in (2, 7):
        block = slice(j * width, (j + 1) * width)
        shifts["h" + str(j)] = F.linear(
            pre[other, block] - pre[rows, block], w[:, block]
        )
    lengths = [shifts[m].norm(dim=1) for m in ("h2", "h7")]
    require(tuple(shifts) == p.MODES, "intervention order")
    err = max(
        float((shifts[m].norm(dim=1) - c.flatten().abs()).abs().max())
        for m in ("pc", "random", "aligned")
    )
    require(err < 1e-10, "unmatched dose")
    return (distance, c.flatten(), *lengths), {m: x + d for m, d in shifts.items()}, err


def compare(z, y):
    err = float((z - y).abs().amax())
    require(err <= s.TOL, "direct logit error " + str(err))
    for logits in (z, y):
        top = logits.topk(2).values
        require(bool((top[:, 0] > top[:, 1]).all()), "tied maximum")
    require(t.equal(z.argmax(1), y.argmax(1)), "top discrepancy")
    return err


def js(a, b):
    # Both inputs are log probabilities. Keep tiny values finite even for very unlikely IDs.
    mid = t.logaddexp(a, b) - math.log(2)
    d = ((a.exp() * (a - mid)).sum(1) + (b.exp() * (b - mid)).sum(1)) * 0.5
    require(float(d.min()) >= -1e-12 and float(d.max()) <= math.log(2) + 1e-12, "JS")
    return d.clamp_min(0)


def basic(z, xy):
    lp = z.log_softmax(1)
    require(bool(t.isfinite(lp).all()), "log probabilities")
    top = z.topk(2)
    margin = top.values[:, 0] - top.values[:, 1]
    require(float(margin.min()) > 0, "ambiguous top")
    entropy = -(lp.exp() * lp).sum(1)
    features = [top.indices[:, 0], margin, entropy]
    if xy is not None:
        features.insert(0, z[:, xy[0]] - z[:, xy[1]])
    return lp, features


def changed(z, xy, old, partner):
    lp = z.log_softmax(1)
    top = z.topk(2)
    require(
        bool((top.values[:, 0] > top.values[:, 1]).all()), "ambiguous intervention top"
    )
    result = [top.indices[:, 0], js(old, lp)]
    if xy is None:
        result.append(js(lp, partner))
    else:
        result.insert(0, z[:, xy[0]] - z[:, xy[1]])
    return result
