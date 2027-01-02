"""Standard-library audit. Use --history in a full Git checkout to inspect the actual freezes."""

import argparse
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan09 as p
from plan09 import HERE, need
import audit09
import rows09 as io

PARENT = "6102b989ed5af3d5b51bf2772d9e7a904fed98d8"
PLAN = "a4c555dd85cb008ccdcdde49d9a652ec0a0cc1a3"
STEPS = ("prepared", "solo", "find_raw", "find", "confirm_raw", "decision")


def inventory(name):
    seen = set()
    for line in (HERE / name).read_text().splitlines():
        sha, path = line.split("  ", 1)
        file = HERE / path
        need(
            path not in seen
            and not file.is_symlink()
            and file.resolve().is_relative_to(p.ROOT),
            "inventory path",
        )
        need(p.digest(file) == sha, ("changed", path))
        seen.add(path)
    return seen


def design():
    frozen = inventory("frozen.sha256")
    r = p.inventory()
    meta = p.read(HERE / "roundtrip.json")
    need(
        meta["lists"] == p.schedule(r)
        and meta["roles"] == p.ROLE_SHA
        and meta["tokenizer"] == p.TOK_SHA,
        "inputs",
    )
    need(
        meta["round_trips"] == 1536 * 4117
        and meta["queries"] == 1536 * 4115
        and meta["keys"] == 3072,
        "text check",
    )
    smoke = p.read(HERE / "design/smoke.json")
    need(smoke["weights"] == "random" and smoke["solo"] == 8230, "untrained")
    for s in p.STAGES:
        q = smoke["checks"][s]
        need(
            smoke[s] == 284160
            and q["n"] == 2960
            and q["same_top"]
            and 0 <= q["max_error"] <= 1e-8,
            "untrained checks",
        )
    worlds = p.read(HERE / "design/replay.json")
    need(
        len(worlds) == 6
        and all(0 <= row["max_error"] <= 1e-9 for row in worlds.values()),
        "synthetic replay",
    )
    need(
        not worlds["nearline"]["gate"]["go on"]
        and {v.get("map") for v in worlds.values()} == {None, 0, 1, 2},
        "synthetic coverage",
    )
    print(
        "Design and preflight",
        len(frozen),
        "files",
        meta["round_trips"],
        "round trips",
        flush=True,
    )
    return frozen


def run_links(stages, timeline):
    prior = None
    for s, source in zip(stages, ("prepared", "solo", "find")):
        folder = io.data(s)
        run = p.read(folder / "run.json")
        need(run["plan_commit"] == PLAN and run["seed"] == 209000009, "provenance")
        need(
            re.fullmatch("[0-9a-f]{40}", run["commit"])
            and re.fullmatch("[0-9a-f]{40}", run["tree"]),
            "git hashes",
        )
        if timeline:
            need(run["commit"] == timeline[source], "measured revision")
        start, end = [
            datetime.fromisoformat(run[k + "_utc"]) for k in ("started", "ended")
        ]
        need(start <= end and (prior is None or prior <= start), "stage order")
        prior = end
        if s != "solo":
            need(
                run["selection_sha256"] == p.digest(io.data("solo") / "run.json"),
                "pool lock",
            )
        if s == "confirm":
            for k, name in (("locked", "locked.json"), ("find", "run.json")):
                need(
                    run[k + "_sha256"] == p.digest(io.data("find") / name), k + " lock"
                )


def history(stages, timeline, frozen):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=p.ROOT, text=True).strip()

    def unchanged(sha, paths):
        for i in range(0, len(paths), 60):
            git(
                "diff",
                "--exit-code",
                "--quiet",
                sha,
                "--",
                *[
                    str((HERE / path).resolve().relative_to(p.ROOT))
                    for path in paths[i : i + 60]
                ],
            )

    need(git("rev-parse", PLAN + "^") == PARENT, "parent revision")
    originals = git(
        "ls-tree", "-r", "--name-only", PLAN, "--", "experiments/lrc09/"
    ).splitlines()
    need(len(originals) == 10, "design files")
    git("diff", "--exit-code", "--quiet", PLAN, "--", *originals)
    if not timeline:
        print("Verified original plan. Full timeline is recorded at publication.")
        return
    prev = PLAN
    for k in STEPS:
        if k not in timeline:
            break
        sha = timeline[k]
        need(git("rev-parse", sha + "^") == prev, k + " parent")
        prev = sha
    git("merge-base", "--is-ancestor", prev, "HEAD")
    unchanged(timeline["prepared"], sorted(frozen | {"frozen.sha256"}))
    for s in stages:
        run = p.read(io.data(s) / "run.json")
        need(git("rev-parse", run["commit"] + "^{tree}") == run["tree"], "run tree")
        raw = timeline[s if s == "solo" else s + "_raw"]
        base = "experiments/lrc09/data/" + s
        need(
            not git("ls-tree", "-r", "--name-only", run["commit"], "--", base),
            "outcomes before measurement",
        )
        names = {"start.json", "run.json", *run["sha256"]}
        need(
            set(git("ls-tree", "-r", "--name-only", raw, "--", base).splitlines())
            == {base + "/" + k for k in names},
            "raw archive",
        )
        unchanged(raw, [f"data/{s}/{f}" for f in names])
        if s != "solo":
            scored = timeline["find" if s == "find" else "decision"]
            unchanged(scored, [str(f.relative_to(HERE)) for f in io.data(s).iterdir()])
    print("Verified the Git history of the plan, code, observations and decisions.")


def verify(full=False, published=False):
    frozen = design()
    final = HERE / "timeline.json"
    timeline = p.read(final) if final.is_file() else {}
    stages = [s for s in ("solo", "find", "confirm") if io.data(s).exists()]
    need(stages == ["solo", "find", "confirm"][: len(stages)], "out of order")
    if published or timeline or (HERE / "evidence.sha256").exists():
        extra = inventory("evidence.sha256")
        need(timeline and "timeline.json" in extra, "publication record")
        need(timeline["parent"] == PARENT and timeline["plan"] == PLAN, "timeline")
        need(timeline["stages"] == stages, "missing stage")
        need("frozen.sha256" in extra, "missing plan inventory")
        actual = {
            str(f.relative_to(HERE))
            for f in HERE.rglob("*")
            if f.is_file()
            and not {
                "__pycache__",
                ".pytest_cache",
                ".ruff_cache",
                ".mpl",
            }.intersection(f.parts)
            and f.name not in (".DS_Store", "evidence.sha256")
        }
        covered = {k for k in frozen | extra if not k.startswith("../")}
        need(covered == actual, ("file coverage", sorted(covered ^ actual)))
    run_links(stages, timeline)
    if full:
        history(stages, timeline, frozen)
    if stages:
        audit09.audit(stages[-1])


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--history", action="store_true")
    cli.add_argument("--published", action="store_true")
    args = cli.parse_args()
    verify(args.history, args.published)
