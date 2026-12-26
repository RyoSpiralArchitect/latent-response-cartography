"""Untrained, deterministic, CPU-only test of projection, suffix caching and readout."""

import sys
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_projection as a
import prepare_projection as b
from plan_projection import w, best, require
from smoke06 import random_model


@t.inference_mode()
def smoke():
    model = random_model()
    original = w.design(w.manifest(), 32)
    ids = [
        j
        for j in range(1200, 1500)
        if j
        not in original["keys"]
        + original["decoys"]
        + sum([fr["names"] for fr in original["frames"]], [])
    ]
    data, err = b.angles(model.gpt_neox, original["keys"], ids)
    chosen = [
        best([(idx, *vv) for idx, vv in zip(ids, one, strict=True)]) for one in data
    ]
    errors = [err]
    for k in range(2):
        keys = [key for pair in chosen for key in pair[k][1:3]]
        for j, arm in enumerate(("map", "split")):
            lo, top, delta = a.literal_batch(
                model, original, keys, 4, arm, "colon", 1 + 2 * j
            )
            rows = list(a.b.batch_rows(32, "colon", 4, arm, original, lo, top))
            require(
                len(rows) == 32 and all(len(row) == len(a.sel.TEST) for row in rows),
                "rows",
            )
            errors.append(delta)
    print("Random, maximum error", max(errors))


if __name__ == "__main__":
    smoke()
