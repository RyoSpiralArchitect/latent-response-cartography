"""Check the stop without reading task outcomes. Verify local sealed files if supplied."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import plan as q
from plan import require

ARCHIVE = "4e725dd11442a537eacc80b11cd38666c13f9640ee6ff837ab11d45ff13c3d2d"
RUN = "c21c87fc8acb2ed22c93fde7953a825c4865bedc"
TREE = "524221f1b580302aef69e4a7b859dbaa6a84c783"
ERROR = 0.0002946103902559116
FRAME = (66, "hold", 0)


def check(sealed=None):
    info = json.loads((HERE / "start.json").read_bytes())
    require(
        info["commit"] == RUN
        and info["tree"] == TREE
        and info["experiment"] == "LRC-08B",
        "attempt",
    )
    require(
        info["inventory_sha256"] == q.ev.sha(q.HERE / "inputs.json")
        and info["vectors_sha256"] == q.ev.sha(q.HERE / "vectors.json"),
        "inputs",
    )
    require(
        (HERE / "exit").read_text().strip() == "1" and not (HERE / "run.json").exists(),
        "stop",
    )
    log = (HERE / "progress.txt").read_text().splitlines()
    require(
        log[1:3] == [RUN, TREE]
        and log[-2] == "ValueError: direct logit error " + str(ERROR)
        and ERROR > 1e-8,
        "failure",
    )
    progress = [int(r.split("/")[0]) for r in log if "/960 frames," in r]
    require(progress == [1, *range(10, 661, 10)], "progress")
    hashes = {
        name: h
        for h, name in (
            r.split() for r in (HERE / "sealed.sha256").read_text().splitlines()
        )
    }
    require(
        set(hashes) == set(q.FILES)
        and all(re.fullmatch(r"[a-f0-9]{64}", v) for v in hashes.values()),
        "hash manifest",
    )
    _, items, _, _ = q.manifest()
    frames = list(q.frames())
    expected = [str(lab.trial).encode() for key in frames[:668] for lab in items[key]]
    require(frames[668] == FRAME and expected[-1] == b"7423", "schedule")
    if sealed is not None:
        require(q.ev.sha(sealed) == ARCHIVE, "private archive")
        with tarfile.open(sealed, "r|gz") as t:
            for m in t:
                require(m.isfile(), "regular file")
                fp = t.extractfile(m)
                if m.name == "start.json":
                    require(fp.read() == (HERE / "start.json").read_bytes(), "start")
                    continue
                if m.name[:-4] in q.PATHS:
                    ids = []
                    h = hashlib.sha256()
                    h.update(next(fp))
                    for line in fp:
                        h.update(line)
                        code = line.split(b",", 1)[0]
                        if not ids or code != ids[-1]:
                            ids.append(code)
                    require(ids == expected, "trial order")
                else:
                    h = hashlib.file_digest(fp, "sha256")
                require(hashes.pop(m.name) == h.hexdigest(), "sealed digest")
        require(not hashes, "files")
    print(
        "LRC-08B stopped. Last logged frame",
        progress[-1],
        "max error",
        ERROR,
        "checked private archive",
        sealed is not None,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--sealed", type=Path)
    check(cli.parse_args().sealed)
