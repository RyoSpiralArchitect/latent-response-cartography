"""Run the two fixed U panels once. The matched panel reuses all isolated observations."""

import argparse
import csv
import json
import shutil
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_transfer as a
import measure_rot as prev
from plan_transfer import r, p, require
from measure_rot import m

PLAN_COMMIT = "78be819dc6b51cfc036f8156e0df96a9195492c6"


def panel(model, meta, folder, plan, name, offset):
    folder.mkdir()
    new = name == "new"
    direct = []
    geom = []
    digest = m.vector_hash()
    total = dict.fromkeys(r.FILES, 0)
    start = time.monotonic()
    if not new:
        for key in ("solo.csv", "targets.csv"):
            shutil.copyfile(r.HERE / "data" / key, folder / key)
            total[key] = r.SIZE[key]
    with ExitStack() as stack:
        writers = {}
        for key, header in zip(r.FILES, (r.SOLO, r.PAIRS, r.COORDS), strict=True):
            if new or key == "pairs.csv":
                fp = stack.enter_context(
                    (folder / key).open("x", encoding="ascii", newline="")
                )
                writers[key] = csv.writer(fp, lineterminator="\n")
                writers[key].writerow(header)
        for i in range(r.N):
            known, coeff, anc, x, err = prev.geometry(i + offset, meta["radius"])
            geom.append(err)
            m.update(digest, known, coeff, anc, x)
            if new:
                for label, col in zip(("d", "e", "z"), coeff.tolist(), strict=True):
                    for j, val in enumerate(col):
                        writers["targets.csv"].writerow((i, label, j, val))
                        total["targets.csv"] += 1
                rows, delta = prev.isolated(model, x, i, i in (0, r.N - 1))
                if delta is not None:
                    direct.append([i, -1, "solo", delta])
                writers["solo.csv"].writerows(rows)
                total["solo.csv"] += len(rows)
            for f in range(p.FRAMES):
                fr = p.frame(plan, i, f)
                for arm in r.ARMS:
                    rows, delta = prev.batch(
                        model, fr, i, f, arm, x, anc, r.DIRECT.get((i, f))
                    )
                    if delta is not None:
                        direct.append([i, f, arm, delta])
                    writers["pairs.csv"].writerows(rows)
                    total["pairs.csv"] += len(rows)
            print(
                f"{name} {i + 1}/{r.N}, {total['pairs.csv']} pairs, {time.monotonic() - start:.1f} s",
                flush=True,
            )
    require(total == r.SIZE and len(direct) == (10 if new else 8), "coverage")
    if not new:
        require(digest.hexdigest() == a.VECTORS, "matched geometry")
    receipt = dict(
        meta,
        subpanel=name,
        seed=r.SEED + offset,
        target_seed=r.TARGET + offset,
        held_seed=r.HOLD + offset,
        vector_sha256=digest.hexdigest(),
        geometry=max(geom),
        rows=total,
        direct=direct,
        ended_utc=m.measure.utc(),
        sha256={k: p.base.digest(folder / k) for k in r.FILES},
        new_isolated=1728 if new else 0,
    )
    (folder / "run.json").write_bytes(a.d.encode(receipt))
    return max(geom), digest.hexdigest()


@t.inference_mode()
def run(weights, tokenizer, out):
    dst = out.resolve()
    panels = a.manifest()
    require(
        a.generate(tokenizer) == json.loads((a.HERE / "vocab.json").read_bytes()),
        "token drift",
    )
    model, meta = m.begin(
        weights,
        tokenizer,
        out,
        r.SEED,
        "LRC-06e",
        parent=a.PARENT,
        plan_commit=PLAN_COMMIT,
        panel_sha256=a.PLAN,
        inputs_sha256=a.INPUTS,
        planes=r.N,
        h=r.H,
        dimension=r.DIM,
    )
    result = []
    print("Preflight passed")
    for name, offset in zip(a.PANELS, (0, a.OFFSET), strict=True):
        info = dict(meta, started_utc=m.measure.utc())
        result.append(panel(model, info, dst / name, panels[name], name, offset))
    m.finish(
        meta,
        [name + "/run.json" for name in a.PANELS],
        geometry=max(v[0] for v in result),
        geometry_hashes=[v[1] for v in result],
        context=221184,
        solo=1728,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
