"""Two separate invocations. Save projections first, then evaluate the committed queries."""

import argparse
import csv
import itertools
import math
from pathlib import Path
import sys
import time

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_reuse as d
from plan_reuse import p, r, require, a
import measure07 as prev

m = prev.m
c = m.c


def geometry(i, radius, digest, width=512):
    known, truth, anc, probe, error = prev.prev.geometry(i + d.OFFSET, radius, width)
    m.update(digest, known, truth, anc, probe)
    return known, truth, anc, error


def directions(known, actions):
    basis = known[1:]
    result = {}
    for method in d.METHODS:
        v = t.tensor(actions[method], dtype=t.float64)
        result[method] = v @ basis
    return result


def shared():
    return dict(
        seed=d.SEED,
        parent=d.PARENT,
        plan_commit=d.PROTOCOL,
        inputs_sha256=d.TEMPLATES,
        estimates_sha256=d.ESTIMATES,
        truth_sha256=d.TRUTH,
        pool_sha256=d.POOL_HASH,
        groups=len(d.GROUPS),
    )


def suggest(table, line, ids):
    data = list(zip(ids, (table @ line).tolist(), strict=True))
    pair = d.extrema(data)
    if bool(line.any()):
        require(pair[0] != pair[1], "flat projection")
    else:
        require(pair == (ids[0],) * 2, "zero must stay tied")
    return data, pair


@t.inference_mode()
def prepare(weights, tokenizer, out):
    d.manifest()
    acts = d.all_actions()
    ids = d.pool()
    model, receipt = m.begin(
        weights,
        tokenizer,
        out,
        experiment="LRC-07d-preparation",
        **shared(),
        inference_prompts=0,
    )
    tab = model.gpt_neox.embed_in(t.tensor(ids))
    emb = tab / tab.norm(dim=1, keepdim=True)
    original = m.vector_hash()
    digest = m.vector_hash()
    m.update(digest, tab)
    errors = []
    coeffs = []
    picks = []
    name = d.PREP[1]
    with Path(name).open("x", encoding="ascii", newline="") as fp:
        wr = csv.writer(fp, lineterminator="\n")
        wr.writerow(d.SCORES)
        for i in d.GROUPS:
            known, truth, _, err = geometry(i, receipt["radius"], original)
            require(truth[0].tolist() == acts[i]["truth"], "privileged direction")
            lines = directions(known, acts[i])
            errors.append(err)
            for key, line in lines.items():
                m.update(digest, line)
                scores, chosen = suggest(emb, line, ids)
                wr.writerows((i, key, *pair) for pair in scores)
                picks.append((i, key, *chosen))
                coeffs.extend((i, key, j, v) for j, v in enumerate(acts[i][key]))
    require(original.hexdigest() == d.GEOMETRY, "06e geometry")
    a.est.write(Path(d.PREP[0]), d.ACTS, coeffs)
    a.est.write(Path(d.PREP[2]), d.CHOSEN, picks)
    require(len(picks) == 96 * 6 and len(coeffs) == 96 * 6 * 8, "query plan")
    m.finish(
        receipt,
        d.PREP,
        rows=d.P_ROWS,
        geometry=max(errors),
        direct=[],
        source_vectors=original.hexdigest(),
        vector_sha256=digest.hexdigest(),
    )


def points(net, i, known, acts, words, radius):
    center = known[0]
    lines = directions(known, acts)
    records = []
    error = 0.0
    for style, key in d.MODES_BY_METHOD:
        line = lines[key]
        if style == "word":
            pair = net.embed_in(t.tensor(words[i, key]))
            records.extend(pair)
            continue
        sine = (
            (1 / math.sqrt(2) if style == "wide" else 1 / 64)
            if bool(line.any())
            else 0.0
        )
        pair = t.stack(
            [
                radius * (math.sqrt(1 - sine * sine) * center + sign * sine * line)
                for sign in p.SIGNS
            ]
        )
        error = max(
            error,
            float((pair.norm(dim=1) / radius - 1).abs().amax()),
            abs(float((pair[0] - pair[1]).norm()) / radius - 2 * sine),
        )
        records.extend(pair)
    require(len(records) == d.POINTS and error < 1e-11, "two continuous distances")
    return t.stack(records), error


def batch(model, fr, style, arm, x, anchors, check):
    net = model.gpt_neox
    stem_ids = t.tensor([d.stem(fr, style, (arm, s, o)) for s, o in r.CELLS])
    end_ids = t.tensor([d.suffix(fr, style, j) for j in range(len(x))])
    prefix = c.embed(net, stem_ids, anchors)
    ends = c.embed(net, end_ids, x)
    cache = net(inputs_embeds=prefix, use_cache=True).past_key_values
    require(cache.get_seq_length() == prefix.size(1), "cache")
    cache.batch_repeat_interleave(len(x))
    z = model.embed_out(
        net(
            inputs_embeds=ends.repeat(4, 1, 1), past_key_values=cache, use_cache=True
        ).last_hidden_state[:, -1]
    )
    require(z.dtype == t.float64 and z.shape == (4 * d.POINTS, 50304), "logits")
    left, right = fr["names"][:2]
    error = None
    if check is not None:
        full = t.cat([prefix[check : check + 1].repeat(len(x), 1, 1), ends], dim=1)
        direct = model(inputs_embeds=full, use_cache=False, logits_to_keep=1).logits[
            :, -1
        ]
        sub = z[check * len(x) : (check + 1) * len(x)]
        error = c.compare(sub, direct)
        require(
            t.equal(
                (direct[:, left] - direct[:, right]).sign(),
                (sub[:, left] - sub[:, right]).sign(),
            ),
            "two choices",
        )
    lp, (lo, leaders, *_) = c.basic(z, (left, right))
    js = c.js(lp[::2], lp[1::2])
    return (
        lo.view(4, -1, 2).tolist(),
        leaders.view(4, -1, 2).tolist(),
        js.view(4, -1).tolist(),
        error,
    )


def append(output, labels, values, trials, i, f, fr, style, arm):
    lo, top, js, _ = values
    for u, (s, o) in enumerate(r.CELLS):
        idx = trials[i, f, (style, arm, s, o)]
        labels.append(
            (
                idx,
                i,
                f,
                style,
                arm,
                s,
                o,
                d.answer(fr, style, (arm, s, o)),
                *fr["names"][:2],
            )
        )
        for z, (mode, method) in enumerate(d.MODES_BY_METHOD):
            output.append((idx, mode + "_" + method, *lo[u][z], *top[u][z], js[u][z]))


@t.inference_mode()
def run(weights, tokenizer, out):
    panel = d.manifest()
    acts, words = d.replay()
    trials = {key: t for t, key in d.assignments().items()}
    model, receipt = m.begin(
        weights,
        tokenizer,
        out,
        experiment="LRC-07d",
        **shared(),
        prepared_sha256=p.base.digest(d.PREPARED / "run.json"),
        chosen_sha256=p.base.digest(d.PREPARED / "chosen.csv"),
    )
    direct = []
    errors = []
    original = m.vector_hash()
    digest = m.vector_hash()
    output = []
    labels = []
    start = time.monotonic()
    print("Preflight passed")
    for i in d.GROUPS:
        known, truth, anc, err = geometry(i, receipt["radius"], original)
        require(truth[0].tolist() == acts[i]["truth"], "privileged reference")
        x, eps = points(model.gpt_neox, i, known, acts[i], words, receipt["radius"])
        # The privileged wide action must agree with the corresponding demonstration vectors.
        j = 2 * d.MODES_BY_METHOD.index(("wide", "truth"))
        errors.append(max(err, eps, float((x[j : j + 2] - anc[[0, 2]]).abs().amax())))
        require(errors[-1] < 1e-11, "true direction")
        m.update(digest, anc, x)
        for f, style, arm in itertools.product(d.FRAMES, d.STYLES, r.ARMS):
            fr = panel[i, f]
            values = batch(model, fr, style, arm, x, anc, a.DIRECT.get((i, f)))
            if values[-1] is not None:
                direct.append([i, f, style, arm, values[-1]])
            append(output, labels, values, trials, i, f, fr, style, arm)
        print(
            f"{i + 1}/96 groups, {len(labels) * d.POINTS} prompts, {time.monotonic() - start:.1f} s",
            flush=True,
        )
    require(original.hexdigest() == d.GEOMETRY and len(direct) == 16, "source vectors")
    for name, rows, header in zip(
        d.RAW, (output, labels), (a.OUTPUT, d.LABELS), strict=True
    ):
        require(len(rows) == d.ROWS[name], "row count")
        a.est.write(Path(name), header, sorted(rows))
    m.finish(
        receipt,
        d.RAW,
        direct=direct,
        rows=d.ROWS,
        prompts=d.PROMPTS,
        geometry=max(errors),
        source_vectors=original.hexdigest(),
        vector_sha256=digest.hexdigest(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("step", choices=("prepare", "run"))
    opt = cli.parse_args()
    (prepare if opt.step == "prepare" else run)(opt.weights, opt.tokenizer, opt.out)
