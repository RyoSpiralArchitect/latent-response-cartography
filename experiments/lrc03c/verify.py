"""Regenerate the matched tables and independently reconstruct all one-bit changes."""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matched as panel
from matched import base, require
import assess
import audit
import precision
import single

COMMIT = "6cd2bd738d7f4d1ad4813a717da3e554aa2fda7b"
TREE = "7ee727f35e31f91b022dceb5a783c816209d80e9"
RAW = "f5ef030238e34b50824471f5d312bf59329bfe744256372ba07bb9a46228ad0e"
DATA = panel.HERE / "data"
DERIVED = {
    "decision.json",
    "precision.csv",
    "switches.csv",
    "summaries.csv",
    "units.csv",
    "single.csv",
}


def inventory():
    expected = {
        "contract.md",
        "matched.py",
        "frames.json",
        "run_matched.py",
        "assess.py",
        "test_matched.py",
        "audit.py",
        "readouts.md",
        "single.md",
        "single.py",
        "test_single.py",
        "precision.py",
        "test_precision.py",
        "data/run.json",
        "data/readouts.csv.gz",
        "../lrc03/gap.py",
        "../lrc03/frames.json",
        "../lrc03/acquire.py",
        "../lrc03b/spans.py",
        "../lrc03b/frames.json",
        "../lrc02/measure.py",
        "../lrc02/panel.py",
        "../lrc02/score.py",
        "../lrc02x/cross.py",
    } | {"data/" + t for t in DERIVED}
    for line in (panel.HERE / "evidence.sha256").read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        require(name in expected and base.digest(panel.HERE / name) == sha, name)
        expected.remove(name)
    require(not expected, "incomplete inventory")
    meta = json.loads((DATA / "run.json").read_bytes())
    require(
        (meta["commit"], meta["tree"], meta["readouts_sha256"]) == (COMMIT, TREE, RAW),
        "pin",
    )
    require(
        base.digest(panel.HERE.parent / "lrc00b/requirements.lock") == base.LOCK, "lock"
    )


def verify():
    inventory()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "score"
        result = assess.evaluate(DATA, out)
        precision.export(DATA, out / "precision.csv")
        single.export(DATA, out / "single.csv")
        for name in sorted(DERIVED):
            require((DATA / name).read_bytes() == (out / name).read_bytes(), name)
    audit.audit(DATA, result)
    print(
        "LRC-03C",
        panel.ROWS,
        "readouts, all tables reproduced, support",
        result["support"],
    )


if __name__ == "__main__":
    verify()
