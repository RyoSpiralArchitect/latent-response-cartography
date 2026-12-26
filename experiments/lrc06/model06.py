"""Pinned offline runner and geometry, shared by the solo calibration and the test."""

import hashlib
import math
import sys
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import design06 as d
from design06 import p, require, s
import circuit05 as c
import acquire
import measure


def begin(weights, tokenizer, out, seed, experiment, **fields):
    out = out.resolve()
    require(
        out.is_relative_to(d.HERE.parents[1] / "runs") and not out.exists(),
        "fresh output under runs",
    )
    _, meta = measure.preflight(weights, tokenizer)
    for k in ("panel_sha256", "inputs_sha256"):
        del meta[k]  # 02's panel is only an environment cross-check
    model = acquire.load_model(weights, out, seed)
    from transformers.models.gpt_neox import modeling_gpt_neox as impl

    require(
        p.base.digest(Path(impl.__file__)) == s.SOURCE
        and model.config.hidden_size == 512
        and model.config.num_attention_heads == 8
        and len(model.gpt_neox.layers) == 6
        and model.gpt_neox.layers[2].use_parallel_residual,
        "pinned source",
    )
    radius = float(model.gpt_neox.embed_in.weight[2:50277].norm(dim=1).median())
    require(0 < radius < 100, "radius")
    meta.update(
        experiment=experiment,
        source_sha256=s.SOURCE,
        radius=radius,
        seed=seed,
        attention_softmax="float32",
        rotary_frequency="float32",
        started_utc=measure.utc(),
        **fields,
    )
    Path("start.json").write_bytes(d.encode(meta))
    return model, meta


def finish(meta, files, **fields):
    require(
        not measure.git("status", "--porcelain")
        and measure.git("rev-parse", "HEAD") == meta["commit"],
        "source changed",
    )
    meta.update(
        ended_utc=measure.utc(),
        sha256={f: p.base.digest(Path(f)) for f in files},
        **fields,
    )
    Path("run.json").write_bytes(d.encode(meta))
    print("Complete", meta["sha256"], flush=True)


def axes(seed, width, n=3):
    g = t.Generator().manual_seed(seed)
    noise = t.randn(n, width, dtype=t.float64, generator=g)
    basis = []
    for row in noise:
        z = row.clone()
        for e in basis:
            z -= e * (e @ z)
        basis.append(z / z.norm())
    mat = t.stack(basis)
    err = float((mat @ mat.T - t.eye(n)).abs().amax())
    require(err < 1e-11, "orthogonality")
    return mat, err


def square(seed, radius, ks, width=512):
    (v, u, w), err = axes(seed, width)
    pts = []
    for k in ks:
        h = 2.0 ** (-k)
        x = t.stack(
            [
                radius * (math.sqrt(1 - h * h / 2) * v + h * (a * u + b * w) / 2)
                for a, b in p.CORNERS
            ]
        )
        for _, a, b in d.EDGES:
            err = max(err, abs(float((x[a] - x[b]).norm()) / radius - h))
        pts.append(x)
    anc = t.stack([radius * (v + a * u + b * w) / math.sqrt(2) for a, b in p.ANCHORS])
    all_x = t.cat(pts)
    err = max(err, float((t.cat([all_x, anc]).norm(dim=1) / radius - 1).abs().amax()))
    require(err < 1e-11, "square")
    return all_x, anc, err


def update(h, *points):
    for x in points:
        h.update(x.contiguous().numpy().astype("<f8", copy=False).tobytes())


def solo(model, points, ks, i, check):
    net = model.gpt_neox
    z = model.embed_out(
        net(inputs_embeds=points[:, None], use_cache=False).last_hidden_state[:, 0]
    )
    lp, (top, margin, _) = c.basic(z, None)
    err = None
    if check:
        separate = t.cat(
            [
                model(inputs_embeds=batch[:, None], use_cache=False).logits[:, 0]
                for batch in points.split(4)
            ]
        )
        err = c.compare(z, separate)
    pairs = [(j * 4 + a, j * 4 + b) for j in range(len(ks)) for _, a, b in d.EDGES]
    pi, ni = zip(*pairs, strict=True)
    js = c.js(lp[list(pi)], lp[list(ni)])
    return list(d.word_rows(i, ks, top.tolist(), margin.tolist(), js.tolist())), err


def vector_hash():
    return hashlib.sha256()
