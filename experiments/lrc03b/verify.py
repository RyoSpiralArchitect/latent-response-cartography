"""Verify the frozen summaries and independently reconstruct the LRC-03B decision."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spans
import distance
import exchange
import motion
from recount import recount
from spans import base, require

COMMIT = "5b1fd83e201e8461b926c030e802696412b08171"
TREE = "76d934b56d515201923c35a5e32a0f7799792a2d"
RAW = "14f00f399586139c0e965ec01bc5e37e2d816a0fdff7ac585e6792e3c8120507"
DATA = spans.HERE / "data"
DERIVED = {
    "arms.csv",
    "frames.csv",
    "comparisons.csv",
    "cells.csv",
    "decision.json",
    "exchange.csv",
    "motion.csv",
}


def inventory():
    expected = {
        "plan.md",
        "spans.py",
        "frames.json",
        "run_spans.py",
        "distance.py",
        "test_distance.py",
        "motion.py",
        "test_motion.py",
        "../lrc03/gap.py",
        "../lrc03/frames.json",
        "../lrc03/acquire.py",
        "../lrc03/evaluate.py",
        "../lrc03/exchange.py",
        "../lrc03/recount.py",
        "../lrc02/measure.py",
        "../lrc02/panel.py",
        "../lrc02/score.py",
        "../lrc02x/cross.py",
        "data/run.json",
        "data/readouts.csv.gz",
    } | {"data/" + t for t in DERIVED}
    for line in (spans.HERE / "evidence.sha256").read_text().splitlines():
        sha, path = line.split(maxsplit=1)
        require(path in expected and base.digest(spans.HERE / path) == sha, path)
        expected.remove(path)
    require(not expected, "incomplete inventory")
    meta = json.loads((DATA / "run.json").read_bytes())
    require(
        (meta["commit"], meta["tree"], meta["readouts_sha256"]) == (COMMIT, TREE, RAW),
        "pin",
    )
    require(
        base.digest(spans.HERE.parent / "lrc00b/requirements.lock") == base.LOCK, "lock"
    )


def verify():
    inventory()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "score"
        result = distance.evaluate_all(DATA, out)
        exchange.export(DATA, out / "exchange.csv")
        motion.export(DATA, out / "motion.csv")
        for name in sorted(DERIVED):
            require((DATA / name).read_bytes() == (out / name).read_bytes(), name)
    recount(result, DATA, spans, crossed=True)
    print(
        "LRC-03B",
        spans.ROWS,
        "readouts, all tables reproduced, support",
        result["support"],
    )


if __name__ == "__main__":
    verify()
