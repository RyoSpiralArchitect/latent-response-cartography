"""LRC-06c. The direction is hidden from the observer, visible to the stimulus builder."""

import argparse
import csv
import math
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_rot as r
import measure06 as b
from plan_rot import p, require

m = b.m
PLAN_COMMIT = "21aebfb461919b06e4b207023eb2f5276a5b2bf2"


def geometry(i, radius, width=512):
    known, e1 = m.axes(r.SEED + i, width, 1 + r.DIM)
    truth, e2 = m.axes(r.TARGET + i, r.DIM, 2)
    hold, e3 = m.axes(r.HOLD + i, r.DIM, 1)
    weights = t.cat([truth, hold])
    v, basis = known[0], known[1:]
    d, e, z = weights @ basis
    anchors = t.stack(
        [radius * (v + a * d + w * e) / math.sqrt(2) for a, w in p.ANCHORS]
    )
    lines = t.cat((basis, z[None]))
    query = t.stack(
        [
            radius * (math.sqrt(1 - r.H * r.H / 4) * v + sign * (r.H / 2) * lines[j])
            for j, sign in r.QUERY
        ]
    )
    error = max(
        e1,
        e2,
        e3,
        float((t.cat([anchors, query]).norm(dim=1) / radius - 1).abs().amax()),
        float(((query[::2] - query[1::2]).norm(dim=1) / radius - r.H).abs().amax()),
        abs(float(d @ e)),
        abs(float(d @ v)),
        abs(float(e @ v)),
        abs(float(z @ v)),
    )
    require(error < 1e-11, "rotated geometry")
    return known, weights, anchors, query, error


def isolated(model, x, i, check):
    z = model(inputs_embeds=x[:, None], use_cache=False).logits[:, 0]
    lp, (top, margin, _) = b.c.basic(z, None)
    err = None
    if check:
        ref = t.cat(
            [
                model.embed_out(
                    model.gpt_neox(
                        inputs_embeds=s[:, None], use_cache=False
                    ).last_hidden_state[:, 0]
                )
                for s in x.split(2)
            ]
        )
        err = b.c.compare(z, ref)
    js = b.c.js(lp[::2], lp[1::2])
    return [
        (
            i,
            j,
            int(top[2 * j]),
            int(top[2 * j + 1]),
            float(margin[2 * j]),
            float(margin[2 * j + 1]),
            float(js[j]),
        )
        for j in r.SLOTS
    ], err


def batch(model, fr, i, f, arm, x, anchors, check):
    group = [("u", arm, *cell) for cell in r.CELLS]
    net = model.gpt_neox
    stem = b.demo(net, fr, group, anchors)
    ends = b.c.embed(net, t.tensor([p.suffix(fr, 1, j) for j in range(len(x))]), x)
    _, lo, top, _, err = b.read(model, stem, ends, fr["names"][:2], check)
    odds = lo.reshape(4, len(r.SLOTS), 2).tolist()
    leader = top.reshape(4, len(r.SLOTS), 2).tolist()
    rows = [
        (i, f, arm, a, o, j, *odds[cell][j], *leader[cell][j])
        for cell, (a, o) in enumerate(r.CELLS)
        for j in r.SLOTS
    ]
    return rows, err


@t.inference_mode()
def run(weights, tokenizer, out):
    obj = r.manifest()
    require(r.generate(tokenizer) == obj, "inventory")
    model, meta = m.begin(
        weights,
        tokenizer,
        out,
        r.SEED,
        "LRC-06c",
        parent=r.d.PARENT,
        plan_commit=PLAN_COMMIT,
        panel_sha256=r.PLAN,
        inputs_sha256=r.INPUTS,
        planes=r.N,
        target_seed=r.TARGET,
        held_seed=r.HOLD,
        h=r.H,
        dimension=r.DIM,
    )
    direct = []
    geom = []
    digest = m.vector_hash()
    start = time.monotonic()
    with ExitStack() as stack:
        streams = {
            name: stack.enter_context(
                Path(name).open("x", encoding="ascii", newline="")
            )
            for name in r.FILES
        }
        writers = {
            name: csv.writer(fp, lineterminator="\n") for name, fp in streams.items()
        }
        for name, header in zip(r.FILES, (r.SOLO, r.PAIRS, r.COORDS), strict=True):
            writers[name].writerow(header)
        total = dict.fromkeys(r.FILES, 0)
        print("Preflight passed")
        for i in range(r.N):
            known, coeff, anc, x, err = geometry(i, meta["radius"])
            geom.append(err)
            m.update(digest, known, coeff, anc, x)
            for label, col in zip(("d", "e", "z"), coeff.tolist(), strict=True):
                for j, val in enumerate(col):
                    writers["targets.csv"].writerow((i, label, j, val))
                    total["targets.csv"] += 1
            rows, delta = isolated(model, x, i, i in (0, r.N - 1))
            if delta is not None:
                direct.append([i, -1, "solo", delta])
            writers["solo.csv"].writerows(rows)
            total["solo.csv"] += len(rows)
            for f in range(p.FRAMES):
                fr = p.frame(obj, i, f)
                for arm in r.ARMS:
                    rows, delta = batch(
                        model, fr, i, f, arm, x, anc, r.DIRECT.get((i, f))
                    )
                    if delta is not None:
                        direct.append([i, f, arm, delta])
                    writers["pairs.csv"].writerows(rows)
                    total["pairs.csv"] += len(rows)
            for fp in streams.values():
                fp.flush()
            print(
                f"{i + 1}/{r.N} groups, {total['pairs.csv']} pairs, {time.monotonic() - start:.1f} s",
                flush=True,
            )
    require(total == r.SIZE and len(direct) == 10, "complete panel")
    m.finish(
        meta,
        r.FILES,
        direct=direct,
        geometry=max(geom),
        vector_sha256=digest.hexdigest(),
        rows=total,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
