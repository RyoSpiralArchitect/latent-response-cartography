"""Verify the recovery and sensitivity tables without loading model weights."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reread
from archive import HERE, digest, require

FILES = {
    "magnitude00b.csv",
    "deletions00b.csv",
    "queries04.csv",
    "units04.csv",
    "summary.json",
}
SOURCES = {
    "archive.py",
    "reread.py",
    "context00b.csv.xz",
    "../../lrc00/data/double.csv",
    "../../lrc00b/confirm_ids.csv",
    "../../lrc00b/gate.py",
    "../../lrc00b/freeze.py",
    "../../lrc00b/analyze.py",
    "../../lrc03h/data/readouts.csv.gz",
    "../../lrc04/data/readouts.csv.gz",
    "../../lrc03b/frames.json",
    "../../lrc04/frames.json",
    "../../lrc04/data/units.csv",
} | {
    "../../lrc00b/data/confirm/attempt-2/" + n
    for n in (
        "tables.sha256",
        "confirm_meta.json",
        "confirm_frames.csv",
        "confirm_checks.csv",
        "confirm_solo.csv",
        "confirm_transplants.csv",
    )
}
EXPECTED = SOURCES | {"data/" + name for name in FILES}


def verify():
    todo = set(EXPECTED)
    for line in (HERE / "evidence.sha256").read_text().splitlines():
        sha, name = line.split()
        require(name in todo and digest(HERE / name) == sha, name)
        todo.remove(name)
    require(not todo, "incomplete manifest")
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "check"
        summary = reread.run(target)
        require({f.name for f in target.iterdir()} == FILES, "reported tables")
        for name in FILES:
            require(
                (target / name).read_bytes() == (HERE / "data" / name).read_bytes(),
                name,
            )
    require(
        summary["frame_omissions00b"]["h2"]["survivors"] == "501/rest/B",
        "all deletions",
    )
    require(
        [summary["aligned04"][f]["null_JS_frames"] for f in ("byte", "word")]
        == [352, 322],
        "control JS",
    )
    print(
        "LRC-05 archive check. 294,912 context rows to 32,768 frames and both transplant rules. 48 omissions and head readouts match."
    )


if __name__ == "__main__":
    verify()
