"""One complete panel. Reuse each demonstration prefix across all fixed inquiries."""

import argparse
import csv
import sys
import time
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel06 as h
import model06 as m
from model06 import p, d, c, require, s

PLAN_COMMIT = "9e7ad4697643955aec85fc2624ddae5da2750b0a"


def cached(model, before, ends, index=None):
    """Expand N stems into N x Q independent suffixes, in stem-major order."""
    net = model.gpt_neox
    require(before.shape[1] == p.STEM and ends.shape[1] == p.TAIL, "stem or end length")
    cache = net(inputs_embeds=before, use_cache=True).past_key_values
    require(cache.get_seq_length() == p.STEM, "prefix")
    cache.batch_repeat_interleave(len(ends))
    outputs = net(
        inputs_embeds=ends.repeat(len(before), 1, 1),
        past_key_values=cache,
        use_cache=True,
    )
    state = outputs.last_hidden_state[:, -1]
    z = model.embed_out(state)
    require(
        z.dtype == t.float64 and z.shape == (len(before) * len(ends), 50304), "logits"
    )
    if index is None:
        return z, None
    # Deliberately do not use past key values or the shared output projection call.
    full = t.cat((before[index : index + 1].expand(len(ends), -1, -1), ends), dim=1)
    direct = model(inputs_embeds=full, use_cache=False, logits_to_keep=1).logits[:, -1]
    actual = z[index * len(ends) : (index + 1) * len(ends)]
    error = c.compare(actual, direct)
    return z, (direct, actual, error)


def read(model, stems, ends, xy, check=None):
    z, result = cached(model, stems, ends, check)
    delta = None
    if result is not None:
        direct, actual, delta = result
        require(
            t.equal(
                (direct[:, xy[0]] - direct[:, xy[1]]).sign(),
                (actual[:, xy[0]] - actual[:, xy[1]]).sign(),
            ),
            "choice mismatch",
        )
    lp, (lo, top, margin, _) = c.basic(z, xy)
    return lp, lo, top, margin, delta


def demo(net, fr, group, anchors):
    ids = t.tensor([p.templates(fr, *cell) for cell in group])
    require(bool((ids[ids < 0] <= -5).all()), "stem index")
    return c.embed(net, ids, t.cat([t.zeros_like(anchors), anchors]))


def paired_js(lp):
    # All four corners per square; compute each edge once.
    corners = t.arange(len(lp)).reshape(-1, 4)
    for axis in p.AXES:
        left, right = zip(*[(a, b) for u, a, b in d.EDGES if u == axis], strict=True)
        a, b = corners[:, list(left)].flatten(), corners[:, list(right)].flatten()
        values = c.js(lp[a], lp[b])
        col = t.empty(len(lp), dtype=values.dtype)
        col[a] = col[b] = values
        yield col.tolist()


def batch(model, fr, group, points, anchors, check):
    net = model.gpt_neox
    stems = demo(net, fr, group, anchors)
    ends = c.embed(net, t.tensor([h.suffix(fr, *q) for q in h.QUERIES]), points)
    lp, lo, top, margin, err = read(model, stems, ends, fr["names"][:2], check)
    js = list(paired_js(lp)) if group[0][1] == "map" else [[""] * len(lp)] * 2
    return list(zip(lo.tolist(), top.tolist(), margin.tolist(), *js, strict=True)), err


@t.inference_mode()
def run(weights, tokenizer, out):
    plan = h.manifest()
    require(h.generate(tokenizer) == plan, "token inventory drift")
    model, meta = m.begin(
        weights,
        tokenizer,
        out,
        d.SEED,
        "LRC-06b",
        parent=d.PARENT,
        plan_commit=PLAN_COMMIT,
        panel_sha256=h.PLAN,
        inputs_sha256=h.INPUTS,
        planes=d.N,
        steps=h.STEPS,
    )
    geom = []
    direct = []
    digest = m.vector_hash()
    total = 0
    start = time.monotonic()
    print("Preflight passed")
    with (
        Path("solo.csv").open("x", encoding="ascii", newline="") as a,
        Path("context.csv").open("x", encoding="ascii", newline="") as b,
    ):
        solo = csv.writer(a, lineterminator="\n")
        ctx = csv.writer(b, lineterminator="\n")
        solo.writerow(d.SOLO)
        ctx.writerow(h.HEADER)
        for i in range(d.N):
            x, anc, err = m.square(d.SEED + i, meta["radius"], h.STEPS)
            m.update(digest, x, anc)
            geom.append(err)
            rows, delta = m.solo(model, x, h.STEPS, i, i in (0, d.N - 1))
            if delta is not None:
                direct.append([i, -1, -1, delta])
            solo.writerows(rows)
            for f in range(p.FRAMES):
                fr = p.frame(plan, i, f)
                values = []
                for j, group in enumerate(s.GROUPS):
                    rows, delta = batch(model, fr, group, x, anc, h.DIRECT.get((i, f)))
                    if delta is not None:
                        direct.append([i, f, j, delta])
                    values.extend(rows)
                for key, row in zip(h.keys(i, f), values, strict=True):
                    ctx.writerow((*key, *row))
                total += len(values)
            a.flush()
            b.flush()
            print(
                f"{i + 1}/{d.N} planes, {total} rows, {time.monotonic() - start:.1f} s",
                flush=True,
            )
    require(total == h.READS and len(direct) == 22, "panel completion")
    m.finish(
        meta,
        ["solo.csv", "context.csv"],
        direct=direct,
        geometry=max(geom),
        vector_sha256=digest.hexdigest(),
        solo=d.N * len(h.STEPS) * 4,
        context=total,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
