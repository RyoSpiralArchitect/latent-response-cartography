"""Collect isolated points only. No examples, tasks or selection on a task score."""

import argparse
import csv
import sys
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import model06 as m
from model06 import d


@t.inference_mode()
def run(weights, tokenizer, out):
    model, meta = m.begin(
        weights,
        tokenizer,
        out,
        d.PILOT,
        "LRC-06a",
        parent=d.PARENT,
        planes=d.PRE,
        steps=d.STEPS,
    )
    digest = m.vector_hash()
    geom = []
    direct = []
    file = Path("solo.csv")
    with file.open("x", encoding="ascii", newline="") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(d.SOLO)
        for i in range(d.PRE):
            x, _, err = m.square(d.PILOT + i, meta["radius"], d.STEPS)
            m.update(digest, x)
            geom.append(err)
            rows, delta = m.solo(model, x, d.STEPS, i, i in (0, d.PRE - 1))
            if delta is not None:
                direct.append(delta)
            w.writerows(rows)
    choice = d.selection(file)
    Path("selection.json").write_bytes(d.encode(choice))
    m.finish(
        meta,
        ["solo.csv", "selection.json"],
        geometry=max(geom),
        direct=direct,
        vector_sha256=digest.hexdigest(),
        inputs=d.PRE * len(d.STEPS) * 4,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
