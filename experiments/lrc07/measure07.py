"""One more forward pass per action and trial. Change only the continuous query position."""

import argparse
import math
import sys
import time
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan07 as a
import measure_rot as prev
from plan07 import p, r, require, est

b = prev.b
m = b.m
PLAN_COMMIT = "08f26f52332f4fddd544a374f6b86636d5513eef"


def proposed(known, actions, radius):
    """No access to demonstration embeddings or answers. Same length for each direction."""
    v = known[0]
    basis = known[1:]
    points = [radius * v]
    error = 0.0
    for name in a.SLOTS[:-1]:
        weights = t.tensor(actions[name], dtype=t.float64)
        length = float(weights.norm())
        require(length == 0 or abs(length - 1) < 1e-11, "unit coefficients")
        sine = (
            (r.H / 2 if name.startswith("small") else 1 / math.sqrt(2)) if length else 0
        )
        # The zero estimate abstains and stays at the center.
        line = weights @ basis
        for sign in p.SIGNS:
            points.append(
                radius * (math.sqrt(1 - sine * sine) * v + sign * sine * line)
            )
        error = max(
            error, abs(float((points[-2] - points[-1]).norm()) / radius - 2 * sine)
        )
    x = t.stack(points)
    error = max(error, float((x.norm(dim=1) / radius - 1).abs().amax()))
    require(error < 1e-11, "action geometry")
    return x, error


def stimuli(weights, i, radius, width=512):
    known, truth, anc, _, e0 = prev.geometry(i, radius, width)
    controls = a.actions(weights, i)
    x, e1 = proposed(known, controls, radius)
    # A separate, intentionally privileged baseline literally repeats the keys.
    x = t.cat([x, anc[[0, 2]]])
    controls["repeat"] = truth[0].tolist()
    require(tuple(controls) == a.SLOTS and len(x) == a.QUERIES, "readout order")
    return anc, x, controls, max(e0, e1)


def paired(lp, lo, top, index):
    width = a.QUERIES
    lp = lp.reshape(-1, width, lp.shape[-1])
    odds = lo.reshape(-1, width).tolist()
    leaders = top.reshape(-1, width).tolist()
    left = lp[:, 1::2].flatten(0, 1)
    right = lp[:, 2::2].flatten(0, 1)
    js = b.c.js(left, right).view(len(index), len(a.SLOTS)).tolist()
    for trial, values, winners, dists in zip(index, odds, leaders, js, strict=True):
        yield (trial, "center", values[0], values[0], winners[0], winners[0], 0.0)
        for k, name in enumerate(a.SLOTS):
            j = 2 * k + 1
            yield (
                trial,
                name,
                values[j],
                values[j + 1],
                winners[j],
                winners[j + 1],
                dists[k],
            )


def batch(model, fr, arm, x, anc, ids, direct):
    group = [("u", arm, mapping, o) for mapping, o in r.CELLS]
    net = model.gpt_neox
    stems = b.demo(net, fr, group, anc)
    tails = b.c.embed(net, t.tensor([p.suffix(fr, 1, j) for j in range(len(x))]), x)
    lp, lo, top, _, delta = b.read(model, stems, tails, fr["names"][:2], direct)
    return list(paired(lp, lo, top, ids)), delta


@t.inference_mode()
def run(weights, tokenizer, out, swap=False):
    plan = a.manifest(swap)
    require(a.generate(tokenizer, swap) == plan, "inventory drift")
    frozen = a.read_a()
    order = a.trials()
    model, meta = m.begin(
        weights,
        tokenizer,
        out,
        a.SEED,
        "LRC-07a",
        parent=a.PARENT,
        plan_commit=PLAN_COMMIT,
        estimates_sha256=a.FROZEN,
        marker="U" if swap else "L",
        panel_sha256=a.SWAP_PLAN if swap else a.PLAN,
        inputs_sha256=a.SWAP_INPUTS if swap else a.INPUTS,
        planes=a.N,
    )
    start = time.monotonic()
    direct = []
    geom = []
    digest = m.vector_hash()
    output, labels, actions = [], [], []
    print("Preflight passed")
    for i in range(a.N):
        anc, x, coefs, err = stimuli(frozen, i, meta["radius"])
        m.update(digest, anc, x)
        geom.append(err)
        for name, values in coefs.items():
            actions.extend((i, name, j, v) for j, v in enumerate(values))
        for f in range(a.FRAMES):
            fr = a.frame(plan, i, f)
            for arm in a.ARMS:
                cells = [(arm, mapping, o) for mapping, o in r.CELLS]
                trials = [order[i, f, c] for c in cells]
                rows, err = batch(model, fr, arm, x, anc, trials, a.DIRECT.get((i, f)))
                if err is not None:
                    direct.append([i, f, arm, err])
                output.extend(rows)
                for trial, cell in zip(trials, cells, strict=True):
                    labels.append(
                        (trial, i, f, *cell, a.answers(fr, cell), *fr["names"][:2])
                    )
        print(
            f"{i + 1}/{a.N} groups, {len(labels) * a.QUERIES} prompts, {time.monotonic() - start:.1f} s",
            flush=True,
        )
    require(len(direct) == 8 and len(labels) * a.QUERIES == a.READS, "all prompts")
    for filename, columns, rows in zip(
        a.FILES, (a.OUTPUT, a.LABELS, a.CONTROL), (output, labels, actions), strict=True
    ):
        require(len(rows) == a.COUNTS[filename], "complete")
        est.write(Path(filename), columns, sorted(rows))
    m.finish(
        meta,
        a.FILES,
        direct=direct,
        geometry=max(geom),
        vector_sha256=digest.hexdigest(),
        rows=a.COUNTS,
        prompts=a.READS,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("--swap", action="store_true")
    run(**vars(cli.parse_args()))
