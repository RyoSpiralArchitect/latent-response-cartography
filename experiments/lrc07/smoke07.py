"""Only random weights and planted estimates. Compare the direct and cached arms."""

import math
import sys
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure07 as run
from measure07 import a, require
from smoke06 import random_model


@t.inference_mode()
def smoke():
    model = random_model()
    fr = a.frame(a.manifest(), 0, 0)
    weights = {
        (i, arm): a.est.unit([float(i + j - 3 + 2 * bool(suffix)) for j in range(8)])
        for i in range(2)
        for name in a.ARMS
        for suffix in a.SUFFIXES
        for arm in [name + suffix]
    }
    anc, x, _, error = run.stimuli(weights, 0, 1, 64)
    require(
        t.equal(x[-2:], anc[[0, 2]]) and abs(float(x[0].norm()) - 1) < 1e-11, "oracle"
    )
    dim = (x[1] - x[2]) / math.sqrt(2)
    require(abs(float((x[3] - x[4]) @ dim)) < 1e-11, "orthogonal query")
    for suffix in a.SUFFIXES:
        idx = 1 + 2 * a.SLOTS.index("read" + suffix)
        k = 1 + 2 * a.SLOTS.index("small" + suffix)
        change = (x[idx] - x[idx + 1]) / math.sqrt(2)
        require(float((change - (x[k] - x[k + 1]) * 32).abs().max()) < 1e-11, "dose")
    require(float((dim - change).norm()) > 0.1, "banks distinct")
    checks = []
    for j, arm in enumerate(a.ARMS):
        rows, delta = run.batch(model, fr, arm, x, anc, [2, 0, 1, 3], j)
        require(
            len(rows) == 4 * (1 + len(a.SLOTS)) and rows[-1][:2] == (3, "repeat"),
            "arms",
        )
        checks.append(delta)
    i = 0
    zero = {key: [0.0] * 8 for key in weights}
    _, empty, _, _ = run.stimuli(zero, i, 1, 64)
    require(bool((empty[:-2] == empty[0]).all()), "abstention")
    print("Random", error, max(checks))


if __name__ == "__main__":
    smoke()
