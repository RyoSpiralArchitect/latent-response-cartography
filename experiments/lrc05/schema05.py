"""LRC-05 shared file format, index order and preflight expectations."""

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan05 as p
from plan05 import require as require

PLAN_COMMIT = "fb2eeab40760c041a6b06c1c228a1ed9cb7d20d9"
SOURCE = p.prior04.l.heads.LIBRARY
TOL = 1e-8
FRACTION = 0.9422928629569538
SOLO = ("plane", "bos", "point")
KEYS = ("plane", "frame", "axis", "arm", "m", "o", "gap", "point")
BANKS = ("panel_A", "panel_B")
FILES = ("solo", *BANKS)
SIZE = {"solo": p.N * 2 * 8, **{name: p.READS // 2 for name in BANKS}}
QUERIES = tuple(itertools.product(p.GAPS, range(8)))
# Each group of four lists holds (axis,arm) fixed.
GROUPS = tuple(p.LISTS[j : j + 4] for j in range(0, len(p.LISTS), 4))
# One of the four physical list indices in each group, rotating across checks.
DIRECT = {(0, 0): 0, (0, 4): 1, (p.N - 1, 3): 2, (p.N - 1, 7): 3}
GEOMETRY = ("distance", "projection", "h2_length", "h7_length", "js_pair")
COMMON = ("top", "margin", "entropy")


def header(solo=False):
    mode_fields = ("top", "js", "js_partner") if solo else ("lo", "top", "js")
    keys = SOLO if solo else KEYS
    h = [*keys, *(COMMON if solo else ("lo", *COMMON))]
    for a in p.AXES:
        h.extend(f"{a}_{k}" for k in GEOMETRY)
        for mode in p.MODES:
            h.extend(f"{a}_{mode}_{k}" for k in mode_fields)
    return tuple(h)


def panels(name):
    if name == "solo":
        yield from itertools.product(range(p.N), range(2), range(8))
        return
    bank = BANKS.index(name)
    for i, f, item, (gap, v) in itertools.product(
        range(p.N), range(4 * bank, 4 * bank + 4), p.LISTS, QUERIES
    ):
        yield (i, f, *item, gap, v)


def expected():
    return dict(
        experiment="LRC-05",
        plan_commit=PLAN_COMMIT,
        parent=p.PARENT,
        panel_sha256=p.PLAN,
        inputs_sha256=p.INPUTS,
        seed=p.SEED,
        source_sha256=SOURCE,
        attention_softmax="float32",
        rotary_frequency="float32",
        max_allowed_logit_error=TOL,
        step=143000,
        rows=SIZE,
        planes=p.N,
    )
