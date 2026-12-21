"""Regenerate tables and independently audit swaps from the stored readouts."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pairs
from pairs import base, require
import effects
import rebuild

COMMIT = "232201d1d1a10b8093fe95d0eeaf2a7193c15720"
TREE = "6eae3a83224a0cb094ec10f957a658af2d9757e3"
RAW = "7b66ee086e5d311fa3bc3a46e25f7a6ab1dbc9e07f5673f32e415de024a84e00"
DATA = pairs.HERE / "data"
DERIVED = {"decision.json", "pairs.csv", "summaries.csv", "units.csv", "effects.csv"}


def inventory():
    expected = {
        "protocol.md",
        "pairs.py",
        "intervene.py",
        "effects.py",
        "test_effects.py",
        "check_hooks.py",
        "rebuild.py",
        "data/run.json",
        "data/readouts.csv.gz",
        "../lrc03/gap.py",
        "../lrc03/frames.json",
        "../lrc03/acquire.py",
        "../lrc03/recount.py",
        "../lrc03b/spans.py",
        "../lrc03b/frames.json",
        "../lrc02/measure.py",
        "../lrc02/panel.py",
        "../lrc02/score.py",
        "../lrc02x/cross.py",
        "../lrc03/data/readouts.csv.gz",
        "../lrc03b/data/readouts.csv.gz",
    } | {"data/" + t for t in DERIVED}
    for line in (pairs.HERE / "evidence.sha256").read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        require(name in expected and base.digest(pairs.HERE / name) == sha, name)
        expected.remove(name)
    require(not expected, "incomplete inventory")
    meta = json.loads((DATA / "run.json").read_bytes())
    require(
        (meta["commit"], meta["tree"], meta["readouts_sha256"]) == (COMMIT, TREE, RAW),
        "pin",
    )
    require(
        base.digest(pairs.HERE.parent / "lrc00b/requirements.lock") == base.LOCK, "lock"
    )


def verify():
    inventory()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "score"
        result = effects.evaluate(DATA, out)
        for name in sorted(DERIVED):
            require((DATA / name).read_bytes() == (out / name).read_bytes(), name)
    rebuild.recount(DATA, result)
    print(
        "LRC-03I",
        pairs.ROWS,
        "readouts, all tables reproduced, support",
        result["support"],
    )


if __name__ == "__main__":
    verify()
