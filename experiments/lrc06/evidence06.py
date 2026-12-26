"""Small offline checks for the pinned CPU lineage, raw files and public history."""

import hashlib
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import design06 as d
from design06 import require
import read06

PINNED = (
    "python",
    "device",
    "step",
    "dtype",
    "packages",
    "threads",
    "weights_sha256",
    "tokenizer_sha256",
    "lock_sha256",
    "source_sha256",
    "attention_softmax",
    "rotary_frequency",
)
REFERENCE = HERE.parent / "lrc05/data/run.json"


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def stamp(time):
    v = datetime.fromisoformat(time)
    require(v.tzinfo is not None, "UTC timestamp")
    return v.timestamp()


def metadata(loc, experiment, commit, tree, filenames, fields, hashes):
    record = json.loads((loc / "run.json").read_bytes())
    ref = json.loads(REFERENCE.read_bytes())
    require(
        not record.get("synthetic") and record["experiment"] == experiment, "experiment"
    )
    require((record["commit"], record["tree"]) == (commit, tree), "run identity")
    require(
        all(record[key] == ref[key] for key in PINNED)
        and record["source_sha256"] == d.s.SOURCE,
        "lock drift",
    )
    require(
        record["platform"].startswith("Linux-") and "x86_64" in record["platform"],
        "CPU platform",
    )
    require(
        record["radius"] == ref["radius"] and 0 <= record["geometry"] < 1e-11,
        "geometry",
    )
    require(stamp(record["started_utc"]) <= stamp(record["ended_utc"]), "timing")
    require(
        record["sha256"] == hashes and set(hashes) == set(filenames), "receipt hashes"
    )
    for name, value in fields.items():
        require(record[name] == value, "unexpected run field " + name)
    require(
        re.fullmatch("[0-9a-f]{64}", record["vector_sha256"]) is not None, "vector hash"
    )
    for name in filenames:
        require(read06.digest(loc, name) == hashes[name], name + " raw digest")
        require(
            (loc / name).is_file() != (loc / (name + ".gz")).is_file(),
            "one copy " + name,
        )
    return record


def check_direct(record, expected):
    require([row[:-1] for row in record["direct"]] == expected, "reference cells")
    require(all(0 <= row[-1] <= 1e-8 for row in record["direct"]), "reference logits")


def inventory(root, extra):
    def names():
        for path in root.rglob("*"):
            if not path.is_file() or any(
                z.startswith(".") or z == "__pycache__"
                for z in path.relative_to(root).parts
            ):
                continue
            if path == root / "evidence.sha256" or path.suffix == ".pyc":
                continue
            yield path.relative_to(root).as_posix()

    return "".join(
        sha(root / name) + "  " + name + "\n"
        for name in sorted(set(names()) | set(extra))
    )


def check_inventory(root, extra):
    require(
        (root / "evidence.sha256").read_bytes()
        == inventory(root, extra).encode("utf-8"),
        "evidence inventory",
    )


def same(folder, output, names):
    for name in names:
        require(
            (folder / name).read_bytes() == (output / name).read_bytes(),
            "changed " + name,
        )


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT)


def history(sequence, groups):
    """Check declared ancestry, date and source bytes. Requires a non-shallow clone."""
    for old, new in zip(sequence, sequence[1:]):
        require(git("rev-parse", new + "^").decode().strip() == old, "parent of " + new)
    for record, paths in groups:
        commit = record["commit"]
        require(
            git("rev-parse", commit + "^{tree}").decode().strip() == record["tree"],
            "tree of " + commit,
        )
        require(
            int(git("show", "-s", "--format=%ct", commit))
            < stamp(record["started_utc"]),
            "commit timing",
        )
        for path in paths:
            name = path.resolve().relative_to(ROOT).as_posix()
            require(
                git("cat-file", "blob", commit + ":" + name) == path.read_bytes(),
                "source " + name,
            )


def authored(commit):
    return int(git("show", "-s", "--format=%ct", commit))
