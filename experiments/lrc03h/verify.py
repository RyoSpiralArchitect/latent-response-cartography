"""Audit the recorded choice, model controls and head effects without model weights."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze  # Load this experiment's scorer before parent search paths.
import heads
from heads import base, require
import rebuild_heads
import single
import factorial
import compare_swaps

COMMIT = "e857b99785215ef68a92b28e6bce18dda7ca3b21"
TREE = "415e1ad38d122dccd6b330487b9d7d987660bdb6"
RAW = "bb7ee82115dc589a5809cf85714b052d3674c355f1aa9f3439ecdd469ad6fc9c"
DATA = heads.HERE / "data"
DERIVED = {
    "decision.json",
    "units.csv",
    "effects.csv",
    "behavior.csv",
    "single.csv",
    "factorial.csv",
    "quartets.csv",
    "head_ranks.csv",
    "paired.csv",
    "stable.csv",
}
EVIDENCE = {
    "protocol.md",
    "factorial.md",
    "compare_swaps.py",
    "test_compare.py",
    "check_history.py",
    "examples.py",
    "factorial.py",
    "test_factorial.py",
    "test_integrity.py",
    "heads.py",
    "contrast.py",
    "analyze.py",
    "run_heads.py",
    "swaps.py",
    "check_hooks.py",
    "test_heads.py",
    "rebuild_heads.py",
    "data/run.json",
    "data/selection.json",
    "data/readouts.csv.gz",
    "../lrc03c/matched.py",
    "../lrc03c/frames.json",
    "../lrc03c/assess.py",
    "../lrc03c/single.py",
    "../lrc03c/single.md",
    "../lrc03c/data/readouts.csv.gz",
    "../lrc03c/data/single.csv",
    "../lrc03i/pairs.py",
    "../lrc03i/intervene.py",
    "../lrc03i/data/readouts.csv.gz",
    "../lrc03b/spans.py",
    "../lrc03b/frames.json",
    "../lrc03b/data/readouts.csv.gz",
    "../lrc03/gap.py",
    "../lrc03/frames.json",
    "../lrc03/acquire.py",
    "../lrc02/measure.py",
    "../lrc02/panel.py",
    "../lrc02/score.py",
    "../lrc02x/cross.py",
} | {"data/" + name for name in DERIVED}


def inventory():
    require(
        Path(analyze.__file__).resolve() == heads.HERE / "analyze.py", "scorer path"
    )
    expected = set(EVIDENCE)
    for line in (heads.HERE / "evidence.sha256").read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        require(name in expected and base.digest(heads.HERE / name) == sha, name)
        expected.remove(name)
    require(not expected, "incomplete inventory")
    meta = json.loads((DATA / "run.json").read_bytes())
    selection = json.loads((DATA / "selection.json").read_bytes())
    later = {"rows", "readouts_sha256", "ended_utc", "direct_checks", "control_checks"}
    require(
        selection == {k: v for k, v in meta.items() if k not in later},
        "selection record",
    )
    require(
        meta["started_utc"] < selection["selected_utc"] < meta["ended_utc"],
        "time order",
    )
    require(
        (meta["commit"], meta["tree"], meta["readouts_sha256"]) == (COMMIT, TREE, RAW),
        "pin",
    )
    require(
        base.digest(heads.HERE.parent / "lrc00b/requirements.lock") == base.LOCK, "lock"
    )


def verify():
    inventory()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "score"
        result = analyze.evaluate(DATA, out)
        single.export(DATA, out / "single.csv", heads.stages("four_keys"))
        factorial.export(heads.matched.HERE / "data", DATA, out / "factorial.csv")
        compare_swaps.export(DATA, out)
        for name in sorted(DERIVED):
            require((DATA / name).read_bytes() == (out / name).read_bytes(), name)
    rebuild_heads.audit(DATA, result)
    rebuild_heads.check_quartets(DATA)
    print(
        "LRC-03H",
        heads.ROWS,
        "readouts, all tables reproduced, selected",
        result["selected"],
        "support",
        result["support"],
    )


if __name__ == "__main__":
    verify()
