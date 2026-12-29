"""Check geometry, ordering and dense vs cached logits without trained weights."""

import argparse
from pathlib import Path
import sys
import itertools

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure08 as run
from measure08 import a, old, prev, require
from smoke06 import random_model


@t.inference_mode()
def check():
    model = random_model()
    panels, ids, acts, plan = a.manifest()
    idx = {key: j for j, key in ids.items()}
    errors = []
    batches = 0
    for i in [0, plan["zeros"][0]]:
        known, _, anc, _ = prev.geometry(i, 1, run.m.vector_hash(), 64)
        points, eps = run.points(known, acts[i], 1.0)
        errors.append(eps)
        for style, arm, method in itertools.product(a.STYLES, a.ARMS, a.METHODS):
            form = a.layout(style)
            fr = panels[style][i, 0]
            x = points[method]
            j = batches % 4
            vals = prev.batch(model, fr, form, arm, x, anc, j)
            errors.append(vals[-1])
            rows = list(run.collect(vals, idx, i, 0, style, arm, method))
            require(len(rows) == 72, "row count")
            # Build a separate prompt from IDs, replacing negative placeholders by hand.
            trial, name, _, expected_odds, _, lead, _ = rows[18 * j + 1]
            group, f, cell = ids[trial]
            require(
                (group, f, cell) == (i, 0, (style, arm, *a.r.CELLS[j]))
                and name == "B_" + method,
                "trial",
            )
            stem = old.stem(fr, form, cell[1:])
            tail = old.suffix(fr, form, 0)
            seq = t.tensor([stem + tail])
            raw = model.gpt_neox.embed_in(seq.clamp(min=0))
            for k, token in enumerate(stem):
                if token < 0:
                    raw[0, k] = anc[-1 - token]
            line = t.tensor(acts[i][method], dtype=t.float64) @ known[1:]
            target = (
                a.M0 * known[0] - a.DISTANCES[-1] * line
                if bool(line.any())
                else known[0]
            )
            raw[0, len(stem) + tail.index(-1)] = target
            z = model(inputs_embeds=raw, use_cache=False, logits_to_keep=1).logits[
                0, -1
            ]
            left, right = fr["names"][:2]
            errors.append(abs(float(z[left] - z[right]) - expected_odds))
            require(int(z.argmax()) == lead, "vocabulary leader")
            if i in plan["zeros"]:
                require(
                    all(
                        lp == ln and tp == tn and js < 1e-12
                        for _, _, lp, ln, tp, tn, js in rows
                    ),
                    "zero action",
                )
            batches += 1
    require(max(errors) < 1e-8 and batches == 24, "dense comparison")
    print("Random model", batches, "batches, maximum error", max(errors))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--preview", type=Path)
    opt = cli.parse_args()
    check()
    if opt.preview:
        run.preview(opt.preview)
