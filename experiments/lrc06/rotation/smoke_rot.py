"""Known synthetic axes and untrained weights only."""

import sys
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_rot as run
from measure_rot import r, p, require
from smoke06 import random_model


@t.inference_mode()
def smoke():
    model = random_model()
    known, truth, anc, x, err = run.geometry(0, 1, 64)
    require(
        float(((x[:-2:2] - x[1:-2:2]) / r.H - known[1:]).abs().max()) < 1e-11,
        "basis order",
    )
    require(
        float(((anc[0] - anc[2]) / (2**0.5) @ known[1:].T - truth[0]).abs().max())
        < 1e-11,
        "anchor direction",
    )
    rows, solo = run.isolated(model, x, 0, True)
    require(len(rows) == 9, "solo count")
    fr = p.frame(r.manifest(), 0, 0)
    errors = [solo]
    for j, arm in enumerate(r.ARMS):
        data, delta = run.batch(model, fr, 0, 0, arm, x, anc, j)
        errors.append(delta)
        require(
            len(data) == 36 and data[-1][:6] == (0, 0, arm, -1, -1, 8), "pair order"
        )
    print("Random rotation smoke", err, max(errors))


if __name__ == "__main__":
    smoke()
