"""LRC-05. Standard library only. Check pins and regenerate the measurements' summaries."""

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze05
import audit05
import details05
import read05
import rounding05
import schema05 as s
import square05
from schema05 import p, require

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
COMMIT = "70d67e989a82073fac0025041b847f1b1ecf9ce0"
TREE = "f685999a074ae80d7831471716ca52f71ae8e413"
PREVIOUS = "4ff0f25aec39291d29b4a487e1e5540d39a8428b"
AUDIT = "a39995ce6f238143d26d882781fc921a6f0f2fbb"
BLINDED = "6f0b76bf890a5b11fb83a6e9fb51e5ebae057baa"
RAW = {
    "solo": "1085b23635927c3bd2da3c8149c677c36314e24dd04a2dc142e6e31154564601",
    "panel_A": "854f02b92532da08620f0580ca43807a95b020a29603789193e97984fb387de1",
    "panel_B": "85552cc3f64d0a45af7b61f69e31a06606b1944cd85d3ab666520ce959e0e1c4",
}
PLAN = {"protocol.md", "plan05.py", "frames.json", "test_plan05.py"}
FROZEN = PLAN | {
    "schema05.py",
    "circuit05.py",
    "reference05.py",
    "measure05.py",
    "smoke05.py",
    "execution.md",
    "read05.py",
    "score05.py",
    "effects05.py",
    "analyze05.py",
    "test_score05.py",
    "synthetic05.py",
}
SECOND = {"audit05.py", "test_audit05.py", "checks.md"}
EXTRA = {"details05.py", "square05.py", "test_square05.py", "square.md"}
SOURCES = set(
    """
../lrc00/data/143000_paired.csv ../lrc00/data/double.csv ../lrc00/data/pc_test.csv
../lrc00/data/prefix.csv ../lrc00/hashes.txt ../lrc00/pilot.py ../lrc00b/confirm_ids.csv
../lrc00b/requirements.lock ../lrc01/data/byte/prefix.csv ../lrc01/data/byte/tokens.json
../lrc01/design.py ../lrc01/panel.json ../lrc02/measure.py ../lrc02/panel.json ../lrc02/panel.py
../lrc02x/cross.py ../lrc02x/frames.json ../lrc03/acquire.py ../lrc03/frames.json ../lrc03/gap.py
../lrc03b/frames.json ../lrc03b/spans.py ../lrc03c/frames.json ../lrc03c/matched.py
../lrc03h/heads.py ../lrc04/frames.json ../lrc04/layout04.py ../lrc04/prior04.py
../lrc04/legacy.txt ../lrc04/data/run.json
""".split()
)
DERIVED = analyze05.FILES | details05.FILES | square05.FILES
EVIDENCE = (
    SOURCES
    | FROZEN
    | SECOND
    | EXTRA
    | {
        "revisit/evidence.sha256",
        "test_tables05.py",
        "rounding05.py",
        "test_rounding05.py",
        "portable.sha256",
        "data/run.json",
        *{"data/" + name + ".csv.gz" for name in s.FILES},
        *{"data/" + name for name in DERIVED},
    }
)


def digest(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def inventory():
    expected_names = {Path(item).name for item in EVIDENCE if item.startswith("data/")}
    require(
        {f.name for f in DATA.iterdir() if not f.name.startswith(".")}
        == expected_names,
        "unexpected data files",
    )
    for source in (
        p,
        s,
        analyze05,
        audit05,
        details05,
        rounding05,
        square05,
        read05,
        analyze05.effects,
        analyze05.sc,
    ):
        require(Path(source.__file__).resolve().parent == HERE, "foreign import")
    todo = set(EVIDENCE)
    for line in (HERE / "evidence.sha256").read_text().splitlines():
        sha, name = line.split()
        require(name in todo and digest(HERE / name) == sha, name)
        todo.remove(name)
    require(not todo, "missing evidence")
    meta = json.loads((DATA / "run.json").read_bytes())
    require(not meta.get("synthetic"), "fixture")
    require(
        (meta["commit"], meta["tree"]) == (COMMIT, TREE) and meta["sha256"] == RAW,
        "run identity",
    )
    require(
        all(
            re.fullmatch("[a-f0-9]{64}", meta[k])
            for k in ("pc1_sha256", "vector_sha256")
        ),
        "tensor hashes",
    )
    old = json.loads((HERE / "../lrc04/data/run.json").read_bytes())
    require(
        all(
            meta[k] == old[k]
            for k in (
                "step",
                "dtype",
                "platform",
                "python",
                "packages",
                "threads",
                "device",
                "source_sha256",
                "attention_softmax",
                "weights_sha256",
                "lock_sha256",
                "tokenizer_sha256",
            )
        ),
        "setup drift",
    )
    require(
        datetime.fromisoformat(meta["started_utc"])
        < datetime.fromisoformat(meta["ended_utc"]),
        "timing",
    )
    read05.inspect(meta)
    return meta


def history(meta):
    root = HERE.parents[1]

    def git(*args):
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=root)

    require(
        git("rev-parse", COMMIT + "^{tree}").decode().strip() == TREE, "execution tree"
    )
    require(git("rev-parse", BLINDED + "^").decode().strip() == AUDIT, "tables parent")
    when = int(git("show", "-s", "--format=%ct", BLINDED))
    require(
        datetime.fromisoformat(meta["started_utc"]).timestamp()
        < when
        < datetime.fromisoformat(meta["ended_utc"]).timestamp(),
        "timing of supplementary tables",
    )
    for sha, parent in (
        (COMMIT, s.PLAN_COMMIT),
        (s.PLAN_COMMIT, PREVIOUS),
        (PREVIOUS, p.PARENT),
        (AUDIT, COMMIT),
    ):
        require(git("rev-parse", sha + "^").decode().strip() == parent, "sequence")
        when = int(git("show", "-s", "--format=%ct", sha))
        require(
            when < datetime.fromisoformat(meta["started_utc"]).timestamp(),
            "commit after start",
        )
    for version, files in [
        (s.PLAN_COMMIT, PLAN),
        (COMMIT, FROZEN | SOURCES),
        (AUDIT, SECOND),
        (BLINDED, EXTRA),
        (PREVIOUS, {"revisit/evidence.sha256"}),
    ]:
        for name in sorted(files):
            path = (HERE / name).resolve()
            original = git(
                "cat-file", "blob", version + ":" + str(path.relative_to(root))
            )
            require(original == path.read_bytes(), "file drift " + name)
    print(
        "Plan, runner, audit, supplements and earlier sources agree with the recorded Git objects."
    )


def regenerate(data, strict=False):
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "scores"
        decisions = analyze05.run(data, target)
        audit05.run(data, target)
        details05.run(target, target)
        square05.run(target, target)
        require(
            {f.name for f in target.iterdir()} == DERIVED, "inventory of derived files"
        )
        different = {
            name
            for name in DERIVED
            if (data / name).read_bytes() != (target / name).read_bytes()
        }
        print(
            len(DERIVED) - len(different),
            "byte-identical native files. Differences:",
            sorted(different),
        )
        require(
            not different or (not strict and different <= rounding05.SPECS.keys()),
            "native replay " + str(sorted(different)),
        )
        rounding05.compare(data, target, HERE / "portable.sha256")
    return decisions


def verify(check_history=False, strict=False):
    meta = inventory()
    if check_history:
        history(meta)
    result = regenerate(DATA, strict)
    print(
        "LRC-05",
        sum(meta["rows"].values()),
        "inputs.",
        len(DERIVED),
        "derived files checked, including the two rest-length fields.",
        {
            q: (r["assignment_gate"], r["h1"]["support"], r["h2"]["support"])
            for q, r in result.items()
        },
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--history",
        action="store_true",
        help="verify the recorded commits with full Git history",
    )
    cli.add_argument(
        "--native",
        action="store_true",
        help="also require native **2 output to be byte-identical to the Linux archive",
    )
    args = cli.parse_args()
    verify(args.history, args.native)
