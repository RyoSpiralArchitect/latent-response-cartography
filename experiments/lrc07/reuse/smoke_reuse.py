"""Deterministic untrained model. Test every layout and direct-vs-cached suffixes."""

import sys
from pathlib import Path
import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_reuse as runner
from measure_reuse import d, m, require
from smoke06 import random_model


@t.inference_mode()
def smoke():
    model = random_model()
    net = model.gpt_neox
    i = 0
    fr = d.frames()[i, 0]
    acts = d.all_actions()
    known, truth, anc, e = runner.geometry(i, 1.0, m.vector_hash(), 64)
    require(acts[i]["truth"] == truth[0].tolist(), "truth")
    ids = d.pool()
    table = net.embed_in(t.tensor(ids))
    table = table / table.norm(dim=1, keepdim=True)
    words = {}
    lines = runner.directions(known, acts[i])
    for key, line in lines.items():
        _, words[i, key] = runner.suggest(table, line, ids)
    _, zero = runner.suggest(table, t.zeros_like(lines["read"]), ids)
    require(zero == (ids[0],) * 2, "zero words")
    points, eps = runner.points(net, i, known, acts[i], words, 1.0)
    errors = [e, eps]
    trials = {key: j for j, key in d.assignments().items()}
    output = []
    labels = []
    for style in d.STYLES:
        for index, arm in enumerate(d.r.ARMS):
            values = runner.batch(model, fr, style, arm, points, anc, index)
            errors.append(values[-1])
            runner.append(output, labels, values, trials, i, 0, fr, style, arm)
            # Directly encode the final twelve queries with token IDs. Only the examples are continuous.
            chosen = [idx for key in d.METHODS for idx in words[i, key]]
            stems = t.tensor([d.stem(fr, style, (arm, *d.r.CELLS[index]))])
            prefix = runner.c.embed(net, stems, anc).repeat(len(chosen), 1, 1)
            ends = t.tensor(
                [[v if j < 0 else j for j in d.suffix(fr, style, 0)] for v in chosen]
            )
            z = model(
                inputs_embeds=t.cat([prefix, net.embed_in(ends)], dim=1),
                use_cache=False,
                logits_to_keep=1,
            ).logits[:, -1]
            x, y = fr["names"][:2]
            expected = t.tensor(values[0][index][-6:], dtype=t.float64).flatten()
            errors.append(float(((z[:, x] - z[:, y]) - expected).abs().amax()))
            require(
                z.argmax(1).view(6, 2).tolist() == values[1][index][-6:], "word IDs"
            )
    require(
        len(output) == 288 and len(labels) == 16 and max(errors) < 1e-8, "rows or cache"
    )
    print("Random", len(output), max(errors))


if __name__ == "__main__":
    smoke()
