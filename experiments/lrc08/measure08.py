"""Change only the last query key. Use the same batch size and evaluator as 07d."""

import argparse
import csv
import itertools
import json
from pathlib import Path
import sys
import time

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan08 as a
from plan08 import old, p, require
import measure_reuse as prev

m = prev.m
FROZEN = a.HERE / "vectors.json"


def pair(center, line, radius, q):
    """m and h are separate coefficients. Renormalizing here would confound them."""
    if not bool(line.any()):
        return t.stack([radius * center] * 2)
    return t.stack([radius * (q.m * center + s * q.h * line) for s in p.SIGNS])


def points(known, weights, radius):
    center = known[0]
    lines = {k: t.tensor(weights[k], dtype=t.float64) @ known[1:] for k in a.METHODS}
    eps = abs(float(lines["read"] @ lines["turn"]))
    result = {}
    for key, line in lines.items():
        nonzero = bool(line.any())
        require(nonzero == any(weights[key]), "fallback")
        errors = [
            eps,
            abs(float(center @ line)),
            abs(float(line.norm()) - int(nonzero)),
        ]
        pairs = []
        for q in a.GRID:
            x = pair(center, line, radius, q)
            mid = (x[0] + x[1]) / (2 * radius)
            delta = (x[0] - x[1]) / (2 * radius)
            mh = (q.m, q.h, q.rho) if nonzero else (1.0, 0.0, 1.0)
            errors.extend(
                [
                    float((mid - mh[0] * center).norm()),
                    float((delta - mh[1] * line).norm()),
                    abs(float(delta.norm()) - mh[1]),
                    float((x.norm(dim=1) / radius - mh[2]).abs().max()),
                ]
            )
            pairs.append(x)
        require(all(0 <= err < 1e-11 for err in errors), "wrong placement")
        eps = max(errors)
        result[key] = t.cat(pairs)
    return result, eps


def materialize(acts, radius):
    """Fingerprint every anchor and query, including zero estimates, before inference."""
    source = m.vector_hash()
    digest = m.vector_hash()
    bundles = {}
    errors = []
    for i in a.GROUPS:
        known, _, anchors, err = prev.geometry(i, radius, source)
        grid, eps = points(known, acts[i], radius)
        m.update(digest, anchors, *(grid[k] for k in a.METHODS))
        errors.extend([err, eps])
        bundles[i] = anchors, grid
    require(source.hexdigest() == old.GEOMETRY, "source geometry drift")
    return bundles, dict(
        source_vectors=source.hexdigest(),
        vector_sha256=digest.hexdigest(),
        geometry=max(errors),
        radius=radius,
    )


def preview(dest):
    _, _, acts, _ = a.manifest()
    radius = json.loads((old.DATA / "run.json").read_bytes())["radius"]
    _, geometry = materialize(acts, radius)
    with dest.open("xb") as fp:
        fp.write(a.r.d.encode(geometry))
    print("Geometry without model", geometry, flush=True)


def collect(values, idx, i, f, style, arm, method):
    odds, leader, js, _ = values
    for j, (s, o) in enumerate(a.r.CELLS):
        tnum = idx[i, f, (style, arm, s, o)]
        for k, q in enumerate(a.GRID):
            yield tnum, q.name + "_" + method, *odds[j][k], *leader[j][k], js[j][k]


@t.inference_mode()
def run(weights, tokenizer, out):
    panels, ids, acts, plan = a.manifest()
    idx = {key: tnum for tnum, key in ids.items()}
    require(len(idx) == a.COUNT, "duplicate key")
    frozen = json.loads(FROZEN.read_bytes())
    bundles, check = materialize(acts, frozen["radius"])
    require(check == frozen, "vector drift")
    labels = [
        a.label(tnum, ids[tnum], panels[style][i, f])
        for tnum, (i, f, (style, *_)) in sorted(ids.items())
    ]
    model, receipt = m.begin(
        weights,
        tokenizer,
        out,
        experiment="LRC-08",
        **plan,
        inventory_sha256=p.base.digest(a.INVENTORY),
        geometry_file_sha256=p.base.digest(FROZEN),
    )
    require(receipt["radius"] == frozen["radius"], "changed median norm")
    old.a.est.write(Path(a.RAW[1]), old.LABELS, labels)
    print("Fixed geometry and input templates verified", flush=True)
    start = time.monotonic()
    direct = []
    output = []
    # Keep a partial log locally even if a later group fails.
    with Path("partial.csv").open("x", encoding="ascii", newline="") as fp:
        wr = csv.writer(fp, lineterminator="\n")
        wr.writerow(old.a.OUTPUT)
        for i in a.GROUPS:
            anc, grid = bundles[i]
            rows = []
            for f, style, arm, key in itertools.product(
                a.FRAMES, a.STYLES, a.ARMS, a.METHODS
            ):
                fr = panels[style][i, f]
                values = prev.batch(
                    model,
                    fr,
                    a.layout(style),
                    arm,
                    grid[key],
                    anc,
                    old.a.DIRECT.get((i, f)),
                )
                if values[-1] is not None:
                    direct.append([i, f, style, arm, key, values[-1]])
                rows.extend(collect(values, idx, i, f, style, arm, key))
            require(
                len(rows) == a.ROWS["output.csv"] // len(a.GROUPS), "incomplete group"
            )
            wr.writerows(rows)
            fp.flush()
            output.extend(rows)
            print(
                f"{i + 1}/96 groups, {2 * len(output)} prompts, {time.monotonic() - start:.1f} s",
                flush=True,
            )
    require(
        2 * len(output) == a.PROMPTS
        and len(direct) * old.POINTS == plan["direct_prompts"],
        "panel completion",
    )
    old.a.est.write(Path(a.RAW[0]), old.a.OUTPUT, sorted(output))
    m.finish(
        receipt,
        a.RAW,
        direct=direct,
        geometry=check["geometry"],
        vector_sha256=check["vector_sha256"],
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
