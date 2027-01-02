"""Exercise suffix ordering, duplicate cache indices and close replays on untrained weights."""

import argparse
from collections import Counter
import math
from pathlib import Path
import sys
import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure08b as run
from measure08b import q, g, old, require
from smoke06 import random_model


@t.inference_mode()
def check(preview):
    tables, items, acts, meta = q.manifest()
    model = random_model()
    require(g.m.measure.__file__.endswith("lrc02/measure.py"), "pinned setup")
    observed = []
    close = []
    for i, pc in g.planes(acts, 1.0, 64):
        if i not in (0, meta["zeros"][0]):
            continue
        for style in q.STYLES:
            key = i, style, 0
            fr = tables[key]
            for arm in ("map", "split"):
                ctx = run.Prefix(model, fr, pc, arm)
                paths = [x for x in q.PATHS if (x == "split") == (arm == "split")]
                tasks = [
                    ((2 * j + k) % 4, path, tick)
                    for j, path in enumerate(paths)
                    for k, tick in enumerate((0, 15191, q.LIMIT))
                ]
                rows = ctx.read(tasks)
                z = ctx.forward(tasks)
                observed.append(ctx.dense(tasks, z))
                # Build a suffix independently for the second member of each pair.
                j, path, tick = tasks[1]
                col = items[key][j]
                seq = old.stem(fr, "short", (arm, col.m, col.o)) + [-5, 27]
                full = model.gpt_neox.embed_in(t.tensor(seq).clamp(min=0))
                for n, value in enumerate(seq[:-2]):
                    if value < 0:
                        full[n] = pc.anc[-value - 1]
                M, H, theta = q.geometry(path, tick)
                full[-2] = M * pc.v - H * pc.line(path, theta) if pc.active else pc.v
                ref = model(
                    inputs_embeds=full[None], use_cache=False, logits_to_keep=1
                ).logits[0, -1]
                observed.append(float((ref - z[3]).abs().max()))
                for r in rows:
                    r.valid(col.X, col.Y)
                    if not pc.active:
                        require(
                            r.pos == r.neg and r.top_p == r.top_n and r.js <= 1e-12,
                            "fallback",
                        )
                observed.append(ctx.dense(tasks[:1], ctx.forward(tasks[:1])))
                require(ctx.base.get_seq_length() == 48, "mutated prefix")
                if key == (0, "hold", 0) and arm == "map":
                    quota = Counter()
                    data, edges = run.acquire(ctx, items[key], ["arc", "aim"], quota)
                    observed.extend(
                        log[-1]
                        for log in run.check_direct(
                            ctx, items[key], ["arc", "aim"], data, edges
                        )
                    )
                    # Force the bracket writer to be covered even if the random leader is constant.
                    starts = edges[:10] or [(0, "arc", 16384)]
                    for cell, k, u in starts:
                        if u + 1 not in data[cell, k]:
                            data[cell, k][u + 1] = ctx.read([(cell, k, u + 1)])[0]
                    observed.append(
                        ctx.brackets(starts, items[key], data, close.append)
                    )
    require(close and all(len(r) == len(q.CLOSE) for r in close), "replay fields")
    require(
        all(math.isfinite(x) and 0 <= x <= 1e-8 for x in observed), "dense mismatch"
    )
    print(
        "Random model",
        len(observed),
        "checks, max absolute error",
        max(observed),
        flush=True,
    )
    if preview:
        t.set_num_threads(8)
        _, record = g.materialize(acts, items)
        with preview.open("xb") as fp:
            fp.write(q.encode(record))
        print(
            "Planned geometry", record["geometry"], record["vector_sha256"], flush=True
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--preview", type=Path)
    check(cli.parse_args().preview)
