"""Select two different out-of-dictionary queries from fixed input embeddings only."""

import argparse
import csv
import sys
from pathlib import Path

import torch as t
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_projection as plan
from plan_projection import w, h, require
import measure_words as b
from measure_words import m


def unit(x):
    return x / x.norm(dim=-1, keepdim=True)


def angles(net, keys, ids):
    """No examples, labels, calibration results or test results."""
    stored = unit(net.embed_in(t.tensor(keys)))
    external = unit(net.embed_in(t.tensor(ids)))
    center = unit(stored.mean(0))
    left, right = stored[::2], stored[1::2]
    diff = left - right
    tangent = unit(diff - (diff @ center)[:, None] * center)
    near, err = b.geometry(net, keys, 1.0)
    err = max(err, float(((near[::2] - near[1::2]) * 32 - tangent).abs().amax()))
    require(err < 1e-11, "same probes")
    values = t.stack([tangent, left, right]) @ external.T
    require(
        bool(t.isfinite(values).all()) and float(values.abs().amax()) <= 1 + 1e-11,
        "angles",
    )
    return values.permute(1, 2, 0).tolist(), err


@t.inference_mode()
def run(weights, tokenizer, out):
    obj = w.manifest()
    tk = Tokenizer.from_file(str(tokenizer))
    ids = plan.candidates(tk, obj)
    model, receipt = m.begin(
        weights,
        tokenizer,
        out,
        plan.SEED,
        "LRC-07c-preparation",
        parent=plan.PARENT,
        plan_commit=plan.PROTOCOL,
        inventory_sha256=w.PLAN,
        groups=len(w.TEST),
        candidates=len(ids),
        inference_prompts=0,
    )
    Path("pool.json").write_bytes(h.d.encode(ids))
    digest = m.vector_hash()
    m.update(digest, model.gpt_neox.embed_in(t.tensor(ids)))
    errors = []
    with (
        open("queries.csv", "x", encoding="ascii", newline="") as fp,
        open("scores.csv", "x", encoding="ascii", newline="") as sp,
    ):
        choices = csv.writer(fp, lineterminator="\n")
        scores = csv.writer(sp, lineterminator="\n")
        choices.writerow(plan.CHOSEN)
        scores.writerow(plan.SCORES)
        for i in w.TEST:
            keys = obj["keys"][i * 16 : i * 16 + 16]
            data, err = angles(model.gpt_neox, keys, ids)
            m.update(digest, model.gpt_neox.embed_in(t.tensor(keys)))
            errors.append(err)
            for j, values in enumerate(data):
                row = [
                    (idx, *projections)
                    for idx, projections in zip(ids, values, strict=True)
                ]
                scores.writerows((i, j, *v) for v in row)
                choices.writerows((i, j, *answer) for answer in plan.best(row))
    plans = plan.reconstruct(Path("."), obj)
    checksum, n = plan.template_hash(obj, plans, plan.winner(), tk)
    require(n == 3 * plan.COUNT, "coverage")
    m.finish(
        receipt,
        plan.PREP,
        roundtrips=n,
        inputs_sha256=checksum,
        rows={"scores.csv": plan.SIZE, "queries.csv": len(w.TEST) * 16},
        vector_sha256=digest.hexdigest(),
        geometry=max(errors),
        direct=[],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
