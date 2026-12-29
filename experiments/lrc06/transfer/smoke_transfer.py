import sys
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_transfer import p, r, a, prev, require
from smoke06 import random_model


@t.inference_mode()
def smoke():
    model = random_model()
    plans = a.manifest()
    errors = []
    for name, offset in zip(a.PANELS, (0, a.OFFSET), strict=True):
        _, _, anc, x, err = prev.geometry(offset, 1, 64)
        errors.append(err)
        for j, arm in enumerate(r.ARMS):
            fr = p.frame(plans[name], 0, 0)
            rows, delta = prev.batch(model, fr, 0, 0, arm, x, anc, j)
            require(len(rows) == 36, "pairs")
            errors.append(delta)
    print("Random", max(errors))


if __name__ == "__main__":
    smoke()
