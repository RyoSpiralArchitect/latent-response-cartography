"""LRC-06d. Fixed square, fixed example order. Change the tokens in three roles."""

import argparse
import csv
import sys
import time
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_roles as r
import measure06 as b
from plan_roles import d, p, require

m = b.m
PLAN_COMMIT = "e6a3cc866640799f7779a0c0c878214aaa0c5c2c"


def batch(model, item, arm, x, anchors, check):
    net = model.gpt_neox
    ends = b.c.embed(net, t.tensor([p.suffix(item, 1, j) for j in range(4)]), x)
    groups = [[(axis, arm, a, o) for a, o in r.SIGNS] for axis in p.AXES]
    xy = item["names"][:2]
    packed = t.cat([b.demo(net, item, g, anchors) for g in groups])
    z, _ = b.cached(model, packed, ends)
    require(bool(t.isfinite(z).all()), "finite logits")
    gap = z.topk(2).values
    require(bool((gap[:, 0] > gap[:, 1]).all()), "leader tie")
    direct = []
    if check is not None:
        for j in range(2):
            idx = j * 4 + check
            full = t.cat([packed[idx : idx + 1].expand(4, -1, -1), ends], dim=1)
            ref = model(inputs_embeds=full, use_cache=False, logits_to_keep=1).logits[
                :, -1
            ]
            actual = z[idx * 4 : idx * 4 + 4]
            direct.append(b.c.compare(actual, ref))
            require(
                t.equal(
                    (actual[:, xy[0]] - actual[:, xy[1]]).sign(),
                    (ref[:, xy[0]] - ref[:, xy[1]]).sign(),
                ),
                "two-choice mismatch",
            )
    values = zip(
        (z[:, xy[0]] - z[:, xy[1]]).tolist(), z.argmax(1).tolist(), strict=True
    )
    return list(values), direct


@t.inference_mode()
def run(weights, tokenizer, out):
    obj = r.manifest()
    require(r.generate(tokenizer) == obj, "inventory drift")
    frames, translate = r.make(obj)
    model, meta = m.begin(
        weights,
        tokenizer,
        out,
        r.SEED,
        "LRC-06d",
        parent=r.PARENT,
        plan_commit=PLAN_COMMIT,
        panel_sha256=r.PLAN,
        inputs_sha256=r.INPUTS,
        planes=r.N,
        steps=[2],
    )
    direct = []
    geom = []
    digest = m.vector_hash()
    start = time.monotonic()
    total = 0
    print("Preflight passed")
    with (
        Path("solo.csv").open("x", encoding="ascii", newline="") as sf,
        Path("context.csv").open("x", encoding="ascii", newline="") as cf,
    ):
        solo = csv.writer(sf, lineterminator="\n")
        ctx = csv.writer(cf, lineterminator="\n")
        solo.writerow(d.SOLO)
        ctx.writerow(r.HEADER)
        for i in range(r.N):
            x, anc, err = m.square(r.SEED + i, meta["radius"], [2])
            geom.append(err)
            m.update(digest, x, anc)
            rows, delta = m.solo(model, x, [2], i, i in (0, r.N - 1))
            if delta is not None:
                direct.append([i, -1, -1, delta])
            solo.writerows(rows)
            for f in range(8):
                fr = p.frame(frames, i, f)
                values = []
                for j, (code, arm) in enumerate(r.TRIALS):
                    item = r.switch(fr, translate, code)
                    rows, errs = batch(model, item, arm, x, anc, r.DIRECT.get((i, f)))
                    direct.extend([i, f, j * 2 + k, e] for k, e in enumerate(errs))
                    values.extend(rows)
                for key, val in zip(r.keys(i, f), values, strict=True):
                    ctx.writerow((*key, *val))
                total += len(values)
            sf.flush()
            cf.flush()
            print(
                f"{i + 1}/{r.N} groups, {total} prompts, {time.monotonic() - start:.1f} s",
                flush=True,
            )
    require(total == r.READS and len(direct) == 82, "completion")
    m.finish(
        meta,
        ["solo.csv", "context.csv"],
        direct=direct,
        geometry=max(geom),
        vector_sha256=digest.hexdigest(),
        solo=r.N * 4,
        context=total,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
