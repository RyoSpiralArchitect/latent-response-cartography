"""Drill of run.sh's confirmation path on made-up tables. Standard library only.

    python3 experiments/lrc00b/drill.py

No model is loaded and nothing is measured. The drill copies the checkout into a throwaway
repository with its own attempt history, starts `run.sh confirm` there with this file as
the interpreter, and checks what the runner refuses, records and allows: the checks before
an attempt, one start at a time, the history that linked worktrees share, another attempt
only with a reason and only before the analysis, an analysis that runs once, and the path
for its correction (protocol.md, step 5).

As the interpreter of run.sh this file stands in for the reference environment and for the
scripts that load the model:

    selftest.py               skipped (it has its own run)
    swap.py --double          copies the archived endpoints
    solo.py, context.py       the real guard, freeze.authorize, then made-up tables
    freeze.py packages        the registered package list
    freeze.py preflight       the real check, told that this is the reference platform
    anything else             the real script, unchanged
"""

import os
import platform
import runpy
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

GIT = ["git", "-c", "user.name=drill", "-c", "user.email=drill@example.invalid", "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
STAGES = ["the judgement checks", "the archived endpoints", "acceptance", "the solo stage", "the context stage", "the analysis"]


def reference():
    """Make this process look like the reference environment to freeze.py."""
    import importlib.metadata as metadata

    local = Path("registered_environment.txt")
    listed = (local if local.is_file() else Path("data/explore_v06/environment.txt")).read_text().split()
    platform.system, platform.machine = (lambda: "Linux"), (lambda: "x86_64")
    platform.python_version_tuple = lambda: ("3", "12", "0")
    metadata.distributions = lambda: [
        SimpleNamespace(metadata={"Name": name}, version=version)
        for name, version in (line.split("==") for line in listed)
    ]


def stage(step, arguments):
    """In place of solo.py or context.py: ask the real guard, then write made-up tables."""
    sys.path.insert(0, os.getcwd())
    import freeze
    import selftest as S

    name = arguments[arguments.index("--stage") + 1]
    threads = 3 if step == "solo" else int(os.environ.get("LRC_THREADS") or freeze.THREADS["context"])
    freeze.authorize(step, name, threads)
    print(f"drill: the {step} stage was authorized with {threads} threads", flush=True)
    while step == "solo" and os.environ.get("DRILL_WAIT") and not Path(os.environ["DRILL_WAIT"]).exists():
        time.sleep(0.05)
    if os.environ.get("DRILL_FAIL") == step:
        raise SystemExit(f"drill: the {step} stage ends abnormally")
    os.makedirs("data", exist_ok=True)
    listed = freeze.manifest()
    same = dict(commit=os.environ["LRC_COMMIT"], dirty_files=os.environ["LRC_DIRTY"])
    if step == "solo":
        words = {}
        for pair, (a, b) in enumerate(listed):
            words.update(S.solo(pair, stay=pair % 4 == 0, tokens=(str(a), str(b)), stage=name))
        S.write(name, "solo", list(words.values()))
        S.swaps(name)
        S.meta(name, "solo_meta", **same)
        freeze.solo_checks(f"data/{name}_solo_checks.csv", len(listed), name)
    else:
        variants = [dict(S.BASE), dict(S.BASE, rest=0.4, donor=0.1), dict(S.BASE, pc1=0.5, flip=0.1, ratio_c=0.3)]
        table = []
        for pair, (a, b) in enumerate(listed):
            table += S.frames(pair, variants[pair % 3], tokens=(str(a), str(b)), stage=name)
        S.context(name, table)
        S.checks(name)
        S.meta(name, "meta", **same)
    freeze.done(step, name)


def interpreter(arguments):
    """What run.sh gets when it calls its interpreter with -I <script> ..."""
    script, rest = arguments[1], arguments[2:]
    if script == "selftest.py":
        print("drill: the judgement checks are not repeated here")
    elif script == "swap.py":
        os.makedirs("data", exist_ok=True)
        shutil.copy("lrc00/double.csv", "data/double.csv")
        print("drill: the archived endpoints are copied, not recomputed")
    elif script in ("solo.py", "context.py"):
        reference()
        stage(script[:-3], rest)
    elif script == "freeze.py" and rest[:1] in (["packages"], ["preflight"]):
        reference()
        sys.argv = [script, *rest]
        runpy.run_path(script, run_name="__main__")
    else:
        os.execv(sys.executable, [sys.executable, *arguments])


def main():
    source = Path(__file__).resolve().parents[2]
    quiet = {k: v for k, v in os.environ.items() if not k.startswith(("LRC", "DRILL", "GIT_"))}
    processes = []
    with tempfile.TemporaryDirectory() as tmp:
        try:
            drill(source, quiet, Path(tmp).resolve(), processes)
        finally:
            for process in processes:  # nothing of the drill outlives it
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
    print("LRC-00-B runner drill passed: 5 attempts on made-up tables, nothing measured")


def drill(source, quiet, root, processes):
    """The scenarios, in a throwaway repository under root."""
    repo, second = root / "repo", root / "linked"
    # The files of this checkout as they are now, committed in a repository of their own.
    listed = subprocess.run(
        ["git", "ls-files", "-z", "-c", "-o", "--exclude-standard"],
        cwd=source, env=quiet, capture_output=True, text=True, check=True,
    ).stdout.split("\0")
    for name in filter(None, listed):
        if (source / name).is_file():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(source / name, repo / name)
    for command in (["init", "-q", "-b", "drill"], ["add", "-A"], ["commit", "-q", "-m", "drill"]):
        subprocess.run(GIT + command, cwd=repo, env=quiet, check=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, env=quiet, capture_output=True, text=True, check=True).stdout.strip()
    subprocess.run(GIT + ["worktree", "add", "-q", str(second), "-b", "drill-linked"], cwd=repo, env=quiet, check=True)
    for checkout in (repo, second):  # run.sh looks for the checkpoint; the drill never opens it
        (checkout / "runs/weights").mkdir(parents=True)
        (checkout / "runs/weights/143000.safetensors").write_bytes(b"")
    python = root / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" -I "{Path(__file__).resolve()}" "$@"\n')
    python.chmod(0o755)
    registry = repo / ".git" / "lrc00b.confirm"
    lock, go = registry / "lock", root / "go"
    base = dict(quiet, PYTHON=str(python))
    frozen = dict(LRC00B_CONFIRM="frozen")

    def start(checkout, **env):
        process = subprocess.Popen(
            ["sh", "experiments/lrc00b/run.sh", "confirm"], cwd=checkout, env=dict(base, **env),
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, start_new_session=True,
        )
        processes.append(process)
        return process

    def run(checkout, **env):
        process = start(checkout, **env)
        out = process.communicate(timeout=600)[0]
        return process.returncode, out

    def by_hand(directory, *arguments, **env):
        done = subprocess.run(
            [str(python), "-I", *arguments], cwd=directory, env=dict(base, **env),
            capture_output=True, text=True, timeout=600,
        )
        return done.returncode, done.stdout + done.stderr

    def events(k):
        """The history of attempt k: each event, with the detail of its end."""
        out = []
        for line in (registry / "attempts.txt").read_text().splitlines():
            parts = line.split("\t")
            if parts[1] == f"attempt {k}":
                out.append(" ".join(parts[2:4]) if parts[2] == "ended" else parts[2])
        return out

    def attempt(k, checkout=repo):
        return checkout / "runs" / "lrc00b.confirm" / f"attempt-{k}"

    def reached(path):
        for _ in range(1200):
            if path.exists():
                return True
            time.sleep(0.05)
        return False

    def refused(result, text):
        code, out = result
        return code == 2 and text in out

    staged = lambda n: ["started"] + ["stage " + s for s in STAGES[:n]]

    # Nothing is recorded for a start that fails a check made before the attempt.
    assert refused(run(repo), "runs once, after the code")
    (repo / "experiments/lrc00b/left.tmp").write_text("x")
    assert refused(run(repo, **frozen), "needs a clean checkout: 1 changed files")
    (repo / "experiments/lrc00b/left.tmp").unlink()
    assert refused(run(repo, **frozen, LRC_THREADS="8"), "uses 16 threads")
    assert refused(run(repo, **frozen, LRC_THREADS="many"), "LRC_THREADS is not a number")
    assert refused(run(repo, **frozen, PYTHON="no-such-python"), "no interpreter")
    assert not registry.exists()

    # Attempt 1 ends abnormally in the solo stage: on record, with its lock released.
    code, out = run(repo, **frozen, DRILL_FAIL="solo")
    assert code == 1 and "the solo stage ends abnormally" in out, out
    assert events(1) == staged(4) + ["ended status 1 during the solo stage"], events(1)
    assert (attempt(1) / "claim.solo").is_file() and not (attempt(1) / "done.solo").exists()
    assert (attempt(1) / "accept.txt").read_text().endswith("ACCEPT yes\n") and not lock.exists()
    record = (attempt(1) / "attempt.txt").read_text().splitlines()
    assert record[:4] == ["attempt 1", f"commit {commit}", f"directory {attempt(1)}", f"registry {registry}"]
    # Another attempt needs a reason, as a sentence.
    assert refused(run(repo, **frozen), "attempt 1: status 1 during the solo stage")
    assert refused(run(repo, **frozen, LRC00B_RERUN="again"), "Set LRC00B_RERUN to the reason")
    assert not attempt(2).exists() and not lock.exists()

    # One start at a time. Attempt 2 holds the lock while a second start is refused, and
    # then ends in the context stage.
    running = start(repo, **frozen, LRC00B_RERUN="drill: attempt 1 ended abnormally in the solo stage", DRILL_WAIT=str(go), DRILL_FAIL="context")
    assert reached(attempt(2) / "claim.solo")
    assert refused(run(repo, **frozen, LRC00B_RERUN="drill: a start at the same time"), "Another confirmation start holds")
    assert refused(run(second, **frozen, LRC00B_RERUN="drill: a start at the same time"), "Another confirmation start holds")
    assert lock.is_dir() and len(events(2)) == 5
    go.write_text("go")
    assert "the context stage ends abnormally" in running.communicate(timeout=600)[0] and running.returncode == 1
    assert events(2) == staged(5) + ["ended status 1 during the context stage"], events(2)
    assert (attempt(2) / "done.solo").is_file() and (attempt(2) / "claim.context").is_file()
    assert not (attempt(2) / "done.context").exists() and not lock.exists()
    go.unlink()

    # A start that is terminated records its end and releases the lock.
    running = start(repo, **frozen, LRC00B_RERUN="drill: attempt 2 ended abnormally in the context stage", DRILL_WAIT=str(go))
    assert reached(attempt(3) / "claim.solo")
    os.killpg(running.pid, signal.SIGTERM)
    running.communicate(timeout=600)
    assert running.returncode == 143, running.returncode
    assert events(3) == staged(4) + ["ended status 143 during the solo stage"], events(3)
    assert not lock.exists()
    # A start that is killed leaves its lock and no end. That is an abnormal end: the
    # lock is removed by hand, and the next attempt needs its reason like any other.
    running = start(repo, **frozen, LRC00B_RERUN="drill: attempt 3 was terminated in the solo stage", DRILL_WAIT=str(go))
    assert reached(attempt(4) / "claim.solo")
    os.killpg(running.pid, signal.SIGKILL)
    running.communicate(timeout=600)
    assert running.returncode == -signal.SIGKILL and lock.is_dir() and events(4) == staged(4)
    assert refused(run(repo, **frozen, LRC00B_RERUN="drill: attempt 4 was killed in the solo stage"), "Remove the lock by hand")
    lock.rmdir()
    assert refused(run(repo, **frozen), "attempt 4: no end on record")

    # Attempt 5 starts from a linked worktree, which shares the history, with LRC_THREADS
    # set but empty. It runs to the end.
    code, out = run(second, **frozen, LRC_THREADS="", LRC00B_RERUN="drill: attempt 4 was killed and its lock removed by hand")
    last = attempt(5, second)
    assert code == 0 and "\nLRC-00-B confirm analysis\n" in out and "\nconclusions\n" in out, out[-2000:]
    assert events(5) == staged(6) + ["analysis started", "ended status 0 during the analysis"], events(5)
    assert f"directory {last}" in (registry / "attempts.txt").read_text() and not lock.exists()
    assert "authorized with 16 threads" in (last / "contextlog").read_text()
    assert all((last / name).is_file() for name in ("claim.solo", "done.solo", "claim.context", "done.context", "analysis.started", "analysis.txt"))
    first = (last / "data/confirm_transplants.csv").read_bytes()
    assert len(first.splitlines()) == 1 + 2 * 512 * 2

    # After the analysis nothing is measured again, from either checkout, whatever the reason.
    for checkout in (repo, second):
        assert refused(
            run(checkout, **frozen, LRC00B_RERUN="drill: one more time for no good reason"),
            "Attempt 5 reached the analysis",
        )
    assert not attempt(6).exists() and not attempt(6, second).exists()
    # A stage started by hand in the attempt directory is no part of a running attempt.
    for script in ("solo.py", "context.py"):
        code, out = by_hand(last, script, "--stage", "confirm", **frozen, LRC_COMMIT=commit, LRC_DIRTY="0")
        assert code and "run.sh does not hold the registry lock" in out, out
    # The tables are analysed once. A correction gives its reason and writes elsewhere.
    code, out = by_hand(last, "analyze.py", "confirm")
    assert code and "These tables have been analysed" in out, out
    code, out = by_hand(last, "analyze.py", "confirm", LRC00B_REANALYSIS="drill: the first report miscounted a column")
    assert code == 0 and "rows whose judgement differs from the first analysis: 0 of 2048" in out, out
    assert (last / "reanalysis-1/confirm_transplants.csv").read_bytes() == first
    assert (last / "data/confirm_transplants.csv").read_bytes() == first
    assert (registry / "attempts.txt").read_text().count("\tstarted\t") == 5


if __name__ == "__main__":
    if sys.argv[1:2] == ["-I"]:
        interpreter(sys.argv[1:])
    else:
        main()
