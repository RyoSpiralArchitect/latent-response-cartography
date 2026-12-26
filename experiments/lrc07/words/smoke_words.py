"""Direct and cached readouts including strictly token-only evaluation. Random weights."""

import sys
from pathlib import Path

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure_words as run
from measure_words import w, require
from smoke06 import random_model


@t.inference_mode()
def smoke():
    model = random_model()
    plan = w.design(w.manifest(), 0)
    near, error = run.geometry(model.gpt_neox, plan["keys"], 1.0)
    _, delta = run.solo(model, near, 0, True)
    errors = [delta]
    for style in w.STYLES:
        for f in (0, 4):
            for j, arm in enumerate(("map", "split")):
                cells = [c for c in w.CELLS if c[0] == arm]
                lo, top, err = run.forward(
                    model, plan, f, cells, style, near if f == 0 else None, j
                )
                errors.append(err)
                rows = list(run.batch_rows(0, style, f, arm, plan, lo, top))
                require(len(rows) == (64 if f == 0 else 32), "row count")
                if f == 0:
                    direct, _, _ = run.forward(model, plan, f, cells, style, None, None)
                    require(
                        max(
                            abs(lit - y)
                            for b in range(4)
                            for k in range(8)
                            for lit, y in zip(lo[b][1][k], direct[b][0][k], strict=True)
                        )
                        < 1e-8,
                        "literal route",
                    )
    print("Random", error, max(errors))


if __name__ == "__main__":
    smoke()
