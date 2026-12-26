"""Verify the LRC-04 archive, then reconstruct its metrics in two ways."""

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze04
import audit04
import prior04
from analyze04 import l, r, require

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
COMMIT = "60399059dbfd4ae3f6d3d9bc9a8261ff06c70c4b"
TREE = "3272d32e598a22a67cb565223f3cda5b8dcf3868"
RAW = "514474fa7c7496db66407fccb692b116892947e5989d91622bd46771f907cb4c"
DERIVED = {
    "behavior.csv",
    "units.csv",
    "grid.csv",
    "effects.csv",
    "decision.json",
    "checks.csv",
    "head_ranks.csv",
    "numerics.csv",
}
FROZEN = {
    "protocol.md",
    "frames.json",
    "layout04.py",
    "rules04.py",
    "measure04.py",
    "smoke04.py",
    "analyze04.py",
}
LOCAL = FROZEN | {
    "test04.py",
    "test_audit04.py",
    "prior04.py",
    "legacy.txt",
    "posthoc04.py",
    "test_posthoc04.py",
    "checks.md",
    "audit04.py",
    "data/run.json",
    "data/readouts.csv.gz",
}
SOURCES = {
    "../lrc00/pilot.py",
    "../lrc00/hashes.txt",
    "../lrc00b/requirements.lock",
    "../lrc01/design.py",
    "../lrc01/panel.json",
    "../lrc01/data/byte/prefix.csv",
    "../lrc01/data/byte/tokens.json",
    "../lrc02/panel.py",
    "../lrc02/measure.py",
    "../lrc02/panel.json",
    "../lrc02x/cross.py",
    "../lrc02x/frames.json",
    "../lrc03/gap.py",
    "../lrc03/acquire.py",
    "../lrc03/frames.json",
    "../lrc03b/spans.py",
    "../lrc03b/frames.json",
    "../lrc03c/matched.py",
    "../lrc03c/frames.json",
    "../lrc03i/pairs.py",
    "../lrc03i/intervene.py",
    "../lrc03h/data/run.json",
    "../lrc03h/heads.py",
    "../lrc03h/swaps.py",
    "../lrc00/data/double.csv",
    "../lrc00/data/143000_paired.csv",
    "../lrc00/data/pc_test.csv",
    "../lrc00/data/prefix.csv",
    "../lrc00b/confirm_ids.csv",
}
EVIDENCE = LOCAL | SOURCES | {"data/" + name for name in DERIVED}


def inventory():
    for source in (l, r, analyze04, audit04, prior04):
        require(
            Path(source.__file__).resolve().parent == HERE,
            "source outside sibling directory",
        )
    expected = set(EVIDENCE)
    for line in (HERE / "evidence.sha256").read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        require(name in expected and l.base.digest(HERE / name) == sha, name)
        expected.remove(name)
    require(not expected, "incomplete inventory")
    require(l.base.digest(HERE / "../lrc00b/requirements.lock") == l.base.LOCK, "lock")
    meta = json.loads((DATA / "run.json").read_bytes())
    require(
        (meta["commit"], meta["tree"], meta["readouts_sha256"]) == (COMMIT, TREE, RAW),
        "run pin",
    )
    require(
        meta["python"] == "3.12.14"
        and meta["platform"].startswith("Linux-")
        and "x86_64" in meta["platform"],
        "environment",
    )
    old = json.loads((HERE / "../lrc03h/data/run.json").read_bytes())
    require(
        all(
            meta[k] == old[k]
            for k in (
                "packages",
                "weights_sha256",
                "tokenizer_sha256",
                "device",
                "step",
                "threads",
                "lock_sha256",
                "dtype",
                "source_sha256",
            )
        ),
        "parent setup",
    )
    return meta


def history(meta):
    root = HERE.parents[1]

    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=root)

    start = datetime.fromisoformat(meta["started_utc"])
    require(git("rev-parse", COMMIT + "^{tree}").decode().strip() == TREE, "tree drift")
    require(
        git("rev-parse", COMMIT + "^").decode().strip() == r.PLAN_COMMIT, "plan parent"
    )
    require(
        git("rev-parse", r.PLAN_COMMIT + "^").decode().strip() == r.PARENT,
        "study parent",
    )
    require(
        datetime.fromisoformat(
            git("show", "-s", "--format=%cI", COMMIT).decode().strip()
        )
        < start,
        "runner chronology",
    )
    for item in FROZEN | SOURCES:
        p = (HERE / item).resolve()
        require(
            git("cat-file", "blob", COMMIT + ":" + str(p.relative_to(root)))
            == p.read_bytes(),
            item,
        )
    for item in ("protocol.md", "layout04.py", "frames.json"):
        require(
            git("cat-file", "blob", r.PLAN_COMMIT + ":experiments/lrc04/" + item)
            == (HERE / item).read_bytes(),
            item,
        )
    print(
        "Plan, runner and pinned source files match. The offline novelty test changed separately."
    )


def verify(check_history=False):
    meta = inventory()
    if check_history:
        history(meta)
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "score"
        result = analyze04.run(DATA, out)
        audit04.run(DATA, out, out)
        for name in sorted(DERIVED):
            require((DATA / name).read_bytes() == (out / name).read_bytes(), name)
    print(
        "LRC-04",
        l.ROWS,
        "readouts. All derived files match.",
        {
            k: (v["diagonal_support"], v["pattern"], v["anchor_support"])
            for k, v in result.items()
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--history",
        action="store_true",
        help="also check full research branch Git history",
    )
    verify(cli.parse_args().history)
