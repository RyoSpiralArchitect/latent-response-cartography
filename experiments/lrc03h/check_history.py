"""Optional provenance audit for a checkout with the full LRC-03 Git history."""

import json
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNNERS = {
    "lrc03": "ad8437252372817d0ef707f98a7e9e316366a136",
    "lrc03b": "5b1fd83e201e8461b926c030e802696412b08171",
    "lrc03i": "232201d1d1a10b8093fe95d0eeaf2a7193c15720",
    "lrc03c": "6cd2bd738d7f4d1ad4813a717da3e554aa2fda7b",
    "lrc03h": "e857b99785215ef68a92b28e6bce18dda7ca3b21",
}
SHARED = (
    "weights_sha256",
    "tokenizer_sha256",
    "step",
    "lock_sha256",
    "python",
    "packages",
    "dtype",
    "device",
    "threads",
)


def git(*args):
    return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=ROOT)


def check(name, commit):
    directory = Path("experiments") / name
    m = json.loads((ROOT / directory / "data/run.json").read_bytes())
    if (
        m["commit"] != commit
        or git("rev-parse", commit + "^{tree}").decode().strip() != m["tree"]
    ):
        raise ValueError(f"{name} runner commit or tree")
    before = datetime.fromisoformat(
        git("show", "-s", "--format=%cI", commit).decode().strip()
    )
    start = datetime.fromisoformat(m["started_utc"])
    end = datetime.fromisoformat(m["ended_utc"])
    if not before < start < end:
        raise ValueError(f"{name} recorded timestamps")
    names = (
        git("ls-tree", "-r", "--name-only", commit, "--", str(directory))
        .decode()
        .splitlines()
    )
    if not names:
        raise ValueError(f"{name} empty runner directory")
    for path in names:
        if git("cat-file", "blob", commit + ":" + path) != (ROOT / path).read_bytes():
            raise ValueError(f"{name} drift in {path}")
    print(
        name,
        commit[:7],
        len(names),
        "frozen files match",
        start.isoformat(),
        end.isoformat(),
    )
    return start, end, [m[field] for field in SHARED]


def main():
    previous = None
    reference = None
    for name, commit in RUNNERS.items():
        try:
            start, end, context = check(name, commit)
        except subprocess.CalledProcessError as e:
            raise SystemExit(
                "Required Git object unavailable. Use the full research branch history."
            ) from e
        if previous is not None and previous > start:
            raise ValueError(f"{name} overlapping runs")
        if reference is not None and reference != context:
            raise ValueError(f"{name} different run settings")
        previous = end
        reference = context
    print("All recorded settings and time order agree.")


if __name__ == "__main__":
    main()
