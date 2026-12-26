"""Verify the frozen summaries and independently reconstruct the LRC-03 decision."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gap
import evaluate
import exchange
from recount import recount
from gap import base, require

COMMIT = "ad8437252372817d0ef707f98a7e9e316366a136"
TREE = "a08ece590a565c4fd6e008e6e47fbf0e5f1d10f4"
RAW = "f7cacc3c13ab84674d511a77f39107086b4b8e0689369b4b5ac1b6425007cbbb"
DATA = gap.HERE / "data"
DERIVED = {
    "arms.csv",
    "frames.csv",
    "comparisons.csv",
    "cells.csv",
    "decision.json",
    "exchange.csv",
}


def inventory():
    expected = {
        "contract.md",
        "gap.py",
        "frames.json",
        "acquire.py",
        "evaluate.py",
        "test_gap.py",
        "exchange.py",
        "recount.py",
        "../lrc02/measure.py",
        "../lrc02/panel.py",
        "../lrc02/score.py",
        "../lrc02x/cross.py",
        "data/run.json",
        "data/readouts.csv.gz",
    } | {"data/" + t for t in DERIVED}
    for line in (gap.HERE / "evidence.sha256").read_text().splitlines():
        sha, path = line.split(maxsplit=1)
        require(path in expected and base.digest(gap.HERE / path) == sha, path)
        expected.remove(path)
    require(not expected, "incomplete inventory")
    meta = json.loads((DATA / "run.json").read_bytes())
    require(
        (meta["commit"], meta["tree"], meta["readouts_sha256"]) == (COMMIT, TREE, RAW),
        "pin",
    )
    require(
        base.digest(gap.HERE.parent / "lrc00b/requirements.lock") == base.LOCK, "lock"
    )


def verify():
    inventory()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "score"
        result = evaluate.evaluate(DATA, out)
        exchange.export(DATA, out / "exchange.csv")
        for name in sorted(DERIVED):
            require((DATA / name).read_bytes() == (out / name).read_bytes(), name)
    recount(result, DATA, gap)
    print(
        "LRC-03",
        gap.ROWS,
        "readouts, all tables reproduced, support",
        result["support"],
    )


if __name__ == "__main__":
    verify()
