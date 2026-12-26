"""Separate pilot, held-out calibration and literal-key evaluation. No training."""

import argparse
import csv
import json
import math
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_words as w
import select_words as select
from plan_words import p, require
import model06 as m

CONTRACT = "671bac217f2c70d05d909fd25908799581c458be"
H = 1 / 32


def geometry(net, keys, radius):
    # This entire function sees the dictionary only, never the task assignment.
    ids = t.tensor(keys)
    table = net.embed_in(ids)
    directions = table / table.norm(dim=1, keepdim=True)
    v = directions.mean(0)
    v = v / v.norm()
    diffs = directions[::2] - directions[1::2]
    tangent = diffs - (diffs @ v)[:, None] * v
    tangent = tangent / tangent.norm(dim=1, keepdim=True)
    near = t.stack(
        [
            radius * (math.sqrt(1 - H * H / 4) * v + s * (H / 2) * axis)
            for axis in tangent
            for s in w.SIGNS
        ]
    )
    err = max(
        float((tangent @ v).abs().amax()),
        float((near.norm(dim=1) / radius - 1).abs().amax()),
        float(((near[::2] - near[1::2]).norm(dim=1) / radius - H).abs().amax()),
    )
    require(
        err < 1e-11 and bool((((near[::2] - near[1::2]) * diffs).sum(1) > 0).all()),
        "tangent geometry",
    )
    return near, err


def solo(model, x, i, check):
    z = model(inputs_embeds=x[:, None], use_cache=False).logits[:, 0]
    lp, (top, margin, _) = m.c.basic(z, None)
    err = None
    if check:
        ref = t.cat(
            [
                model(inputs_embeds=part[:, None], use_cache=False).logits[:, 0]
                for part in x.split(2)
            ]
        )
        err = m.c.compare(z, ref)
    js = m.c.js(lp[::2], lp[1::2])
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
        for j in range(8)
    ], err


def forward(model, plan, f, cells, style, near, check):
    """Expand actual text prefixes, using token IDs for every evaluation position."""
    net = model.gpt_neox
    before = t.tensor([w.stem(plan, f, c, style) for c in cells])
    ids = t.tensor([[key, *w.STYLES[style]] for key in plan["keys"]])
    cache = net(input_ids=before, use_cache=True).past_key_values
    repeats = 32 if near is not None else 16
    require(cache.get_seq_length() == before.size(1), "cache")
    cache.batch_repeat_interleave(repeats)
    if near is None:
        kwargs = {"input_ids": ids.repeat(4, 1)}
    else:
        literal = net.embed_in(ids)
        probe = literal.clone()
        probe[:, 0] = near
        kwargs = {"inputs_embeds": t.cat((probe, literal)).repeat(4, 1, 1)}
    h = net(**kwargs, past_key_values=cache, use_cache=True).last_hidden_state[:, -1]
    z = model.embed_out(h)
    require(
        z.dtype == t.float64
        and z.shape == (4 * repeats, 50304)
        and bool(t.isfinite(z).all()),
        "readout",
    )
    top = z.topk(2)
    require(bool((top.values[:, 0] > top.values[:, 1]).all()), "tied top")
    x, y = plan["frames"][f]["names"][:2]
    err = None
    if check is not None:
        seq = t.cat([before[check : check + 1].repeat(16, 1), ids], dim=1)
        full = model(input_ids=seq, use_cache=False, logits_to_keep=1).logits[:, -1]
        if near is not None:
            embeds = net.embed_in(seq)
            embeds[:, before.size(1)] = near
            probe_ref = model(
                inputs_embeds=embeds, use_cache=False, logits_to_keep=1
            ).logits[:, -1]
            full = t.cat((probe_ref, full))
        actual = z[check * repeats : (check + 1) * repeats]
        err = m.c.compare(full, actual)
        require(
            t.equal(
                (actual[:, x] - actual[:, y]).sign(), (full[:, x] - full[:, y]).sign()
            ),
            "preference",
        )
    return (
        (z[:, x] - z[:, y]).reshape(4, -1, 8, 2).tolist(),
        top.indices[:, 0].reshape(4, -1, 8, 2).tolist(),
        err,
    )


def phase_settings(stage, folder):
    fields = {}
    if stage == "pilot":
        return w.PILOT, tuple(w.STYLES), fields
    file = folder / "pilot/winner.json"
    winner = json.loads(file.read_bytes())["style"]
    require(winner in w.STYLES, "pilot choice")
    fields["pilot_decision_sha256"] = p.base.digest(file)
    if stage == "apply":
        choices = folder / "calibrate/selected.csv"
        fields["selected_sha256"] = p.base.digest(choices)
    return w.TEST, (winner,), fields


def batch_rows(i, style, f, arm, plan, lo, top):
    cal = f < 4
    for b, (a, s, o) in enumerate(c for c in w.CELLS if c[0] == arm):
        pole = s * o * (plan["frames"][f]["split_sign"] if a == "split" else 1)
        prefix = (i, style, f, a, s, o)
        if cal:
            for k, mode in enumerate(w.MODES):
                for j in range(8):
                    yield (*prefix, pole, mode, j, *lo[b][k][j])
        else:
            for j in range(8):
                yield (*prefix, j, *lo[b][0][j], *top[b][0][j])


@t.inference_mode()
def run(weights, tokenizer, out, stage):
    obj = w.manifest()
    tok, *data = w.inventory(tokenizer)
    require(w.layout(*data) == obj, "inventory drift")
    groups, styles, extra = phase_settings(stage, w.HERE / "data")
    if stage == "pilot":
        digest, n = w.check(obj, tok)
        require(digest == w.TEMPLATES and n == 1179648, "text round trip")
        extra["roundtrips"] = n
    model, meta = m.begin(
        weights,
        tokenizer,
        out,
        w.SEED,
        "LRC-07b",
        parent=w.VERSION,
        plan_commit=CONTRACT,
        stage=stage,
        panel_sha256=w.PLAN,
        inputs_sha256=w.TEMPLATES,
        groups=len(groups),
        styles=styles,
        **extra,
    )
    columns = {}
    frames = []
    if stage != "apply":
        columns.update({"solo.csv": select.SOLO, "support.csv": select.CAL})
        frames.extend(range(4))
    if stage != "calibrate":
        columns["test.csv"] = select.TEST
        frames.extend(range(4, 8))
    counts = dict.fromkeys(columns, 0)
    geometry_errors = [0.0]
    checks = []
    digest = m.vector_hash()
    start = time.monotonic()
    print("Preflight passed")
    with ExitStack() as stack:
        writers = {}
        for name, header in columns.items():
            dest = stack.enter_context(
                Path(name).open("x", encoding="ascii", newline="")
            )
            writers[name] = csv.writer(dest, lineterminator="\n")
            writers[name].writerow(header)
        for i in groups:
            plan = w.design(obj, i)
            selected = i in (groups[0], groups[-1])
            near = None
            if stage != "apply":
                near, err = geometry(model.gpt_neox, plan["keys"], meta["radius"])
                geometry_errors.append(err)
                m.update(digest, near)
                rows, error = solo(model, near, i, selected)
                writers["solo.csv"].writerows(rows)
                counts["solo.csv"] += len(rows)
                if selected:
                    checks.append([i, "solo", -1, "solo", error])
            for style in styles:
                for f in frames:
                    name = "support.csv" if f < 4 else "test.csv"
                    for arm in ("map", "split"):
                        cells = [c for c in w.CELLS if c[0] == arm]
                        verify = (
                            (int(i == groups[-1]) * 2 + int(f >= 4))
                            if selected and f % 4 == 0
                            else None
                        )
                        lo, top, error = forward(
                            model,
                            plan,
                            f,
                            cells,
                            style,
                            near if f < 4 else None,
                            verify,
                        )
                        if verify is not None:
                            checks.append([i, style, f, arm, error])
                        for row in batch_rows(i, style, f, arm, plan, lo, top):
                            writers[name].writerow(row)
                            counts[name] += 1
            print(
                f"{i + 1 - groups[0]}/{len(groups)} groups, {counts}, {time.monotonic() - start:.1f} s",
                flush=True,
            )
    require(
        counts == w.counts(stage)
        and [row[:-1] for row in checks] == w.reference(stage, styles),
        "coverage",
    )
    m.finish(
        meta,
        columns,
        rows=counts,
        direct=checks,
        geometry=max(geometry_errors),
        vector_sha256=digest.hexdigest(),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    cli.add_argument("stage", choices=("pilot", "calibrate", "apply"))
    run(**vars(cli.parse_args()))
