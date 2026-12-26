"""No checkpoint. Generate a temporary full-size fixture with known paths and a failing gate."""

import argparse
import csv
import hashlib
import itertools
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze05
import schema05 as s
from schema05 import p, require


def single(i, bos, v):
    # The word changes only along w. It agrees across u.
    top = 10 + int(p.side(v, "w") < 0)
    row = [top, 1, 2]
    if v >= 4:
        return row + [""] * 52
    for a in p.AXES:
        row.extend([1, 0.25 * p.side(v, a), 0.2, 0.3, 0.02])
        for mode in p.MODES:
            if mode == "full":
                row.extend([10 + int(p.side(p.peer(v, a), "w") < 0), 0.02, 0])
            else:
                row.extend([top, 0.001, 0.02])
    return row


def trial(i, f, a, arm, m, o, q, v):
    amplitude = {"map": 0.5, "split": 0.05 if q == 1 else 0.8, "flat": 0}[arm]
    sign = p.side(v, a) * m * o
    lo = 10 + m * 0.7 + o * 0.5 + sign * amplitude
    row = [lo, 11, 1, 2]
    if v >= 4:
        return row + [""] * 52
    for edge in p.AXES:
        row.extend([1, 0.25 * p.side(v, edge), 0.2, 0.3, 0.02])
        for mode in p.MODES:
            factor = 1 if mode in ("full", "rest", ("h7" if q == 1 else "h2")) else 0.02
            delta = 2 * factor * amplitude * sign * int(edge == a)
            row.extend([lo - delta, 11, 0.002])
    return row


def generate(folder):
    folder.mkdir()
    direct = [[i, f, g] + 17 * [0] for i, f in s.DIRECT for g in range(5)]
    direct.extend(
        [i, -1, b] + 17 * [0] for i, b in itertools.product((0, p.N - 1), (0, 1))
    )
    checks = [
        dict(plane=i, batches=42, geometry=0, dose=0, solo_full=0, baseline=0)
        for i in range(p.N)
    ]
    meta = dict(
        **s.expected(),
        synthetic=True,
        weights_sha256=p.base.MODEL,
        tokenizer_sha256=p.base.TOKENIZER,
        lock_sha256=p.base.LOCK,
        device="cpu",
        threads=8,
        dtype="float64",
        radius=1,
        pc1_fraction=s.FRACTION,
        direct=direct,
        checks=checks,
        sha256={},
    )
    for name in s.FILES:
        file = folder / (name + ".csv")
        func = single if name == "solo" else trial
        with file.open("x", encoding="ascii", newline="") as fp:
            writer = csv.writer(fp, lineterminator="\n")
            writer.writerow(s.header(name == "solo"))
            for key in s.panels(name):
                writer.writerow((*key, *func(*key)))
        meta["sha256"][name] = hashlib.sha256(file.read_bytes()).hexdigest()
    (folder / "run.json").write_text(json.dumps(meta, allow_nan=False) + "\n")


def check(out):
    require(out.name.startswith("synthetic"), "use a new synthetic* directory")
    out.mkdir()
    generate(out / "inputs")
    result = analyze05.run(out / "inputs", out / "expected")
    near, far = result["1"], result["4"]
    require(near["assignment_gate"] and not far["assignment_gate"], "opposed gates")
    for h in ("h1", "h2"):
        require(
            near[h]["support"] and near[h]["retained"] == 192 and not far[h]["support"],
            "both directions",
        )
    require(near["cross"]["oriented_robust"] == dict(edges=384, planes=96), "all edges")
    print(
        "SYNTHETIC panel. Both word conditions, the axis switch and the failing control reproduced."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path)
    target = cli.parse_args().out
    if target is not None:
        check(target)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            check(Path(tmp) / "synthetic-check")
