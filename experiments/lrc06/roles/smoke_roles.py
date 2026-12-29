"""Only random weights. Check the two axes and every role combination."""

import sys
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_roles as run
from measure_roles import p, r, m, require
from smoke06 import random_model


@t.inference_mode()
def smoke():
    model = random_model()
    x, anc, error = m.square(r.SEED, 1, [2], 64)
    plan, translate = r.make(r.manifest())
    fr = p.frame(plan, 0, 0)
    checks = []
    all_values = []
    for j, (code, arm) in enumerate(r.TRIALS):
        item = r.switch(fr, translate, code)
        values, errs = run.batch(model, item, arm, x, anc, j % 4)
        checks.extend(errs)
        all_values.extend(values)
    require(
        len(checks) == 20 and len(all_values) == len(list(r.keys(0, 0))) == 320,
        "smoke coverage",
    )
    print("Random", error, max(checks))


if __name__ == "__main__":
    smoke()
