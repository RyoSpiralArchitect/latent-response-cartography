"""LRC-00-B: what must hold before the confirmation pairs or frames are measured.

Standard library only, so that selftest.py can exercise it without the model packages.
The design constants are here once. solo.py, context.py, gate.py and analyze.py read them.

These checks guard against mistakes: a second start, a start from other code or another
environment, a stage run by hand outside an attempt. They cannot stop someone who edits
them. Whether the confirmation was measured once is settled by the public record.

run.sh calls this file for the checks that need Python:

    python -I freeze.py packages                      the installed distributions
    python -I freeze.py preflight <package list>      platform, packages and the ID list
    python -I freeze.py history <registry>            the number of the attempt that may start
    python -I freeze.py record <n> <commit> <registry>    write attempt.txt in an attempt directory
"""

import csv
import hashlib
import math
import os
import platform
import re
import sys
from pathlib import Path

FAMILIES = ["C1", "C2", "C3", "K1", "K2", "K3", "O1", "O2"]
FRAME_SEED = {"explore": 31000, "confirm": 62000, "smoke": 90000}
PAIRS = {"explore": 256, "confirm": 512, "smoke": 8}
SAMPLES = {"explore": 8, "confirm": 8, "smoke": 2}
THREADS = {"solo": 3, "context": 16}
BATCH = 32  # pairs per forward pass in the solo stage, as in swap.py
TOLERANCE = 1e-9  # FP64, largest absolute difference in probability
VOCAB = 50304  # rows of the model's output embedding
CONFIRM_SHA256 = "02e6cfec6e54c05568891bfdcdaa46ce2d971bf107f7209d2328a5257097111d"
REFERENCE = ("Linux", "x86_64", "3", "12")
REGISTERED = "registered_environment.txt"  # the package list of the reference environment
REFUSAL = "The confirmation stage runs once, from run.sh, after the freeze: "


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def manifest(path="confirm_ids.csv"):
    """The committed confirmation pairs, after checking the file's digest and its order."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIRM_SHA256:
        raise SystemExit("confirm_ids.csv is not the committed list")
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    if [r["pair"] for r in rows] != [str(k) for k in range(PAIRS["confirm"])]:
        raise SystemExit("confirm_ids.csv: the pair numbers are not 0 to 511 in order")
    return [(int(r["a"]), int(r["b"])) for r in rows]


def solo_checks(path, pairs, stage):
    """The solo stage's full-swap checks: the largest difference per precision.

    Stops unless there is one row of this stage per forward pass and precision, each a
    finite probability difference, and unless the FP64 rows are inside the tolerance.
    The FP32 rows are reported, not judged.
    """
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if any(r.get("stage") != stage for r in rows):
        raise SystemExit("solo checks: a row is not from this stage")
    seen = sorted((int(r["precision"]), int(r["batch"])) for r in rows)
    if seen != [(p, b) for p in (32, 64) for b in range(math.ceil(pairs / BATCH))]:
        raise SystemExit("solo checks: a forward pass is missing or repeated")
    worst = {}
    for precision in (32, 64):
        values = [float(r["reverse_max_abs"]) for r in rows if int(r["precision"]) == precision]
        if not all(math.isfinite(x) and x >= 0 for x in values):
            raise SystemExit("solo checks: a value is not a finite, non-negative difference")
        worst[precision] = max(values)
    if not worst[64] <= TOLERANCE:
        raise SystemExit(f"the FP64 solo check failed: {worst[64]:.1e}")
    return worst


def packages():
    """The installed distributions, as environment.txt lists them."""
    import importlib.metadata as metadata

    return sorted(d.metadata["Name"] + "==" + d.version for d in metadata.distributions())


def environment(path, here=None, installed=None):
    """What differs from the reference environment: the platform and the package list."""
    problems = []
    if here is None:
        here = (platform.system(), platform.machine(), *platform.python_version_tuple()[:2])
    if tuple(here) != REFERENCE:
        problems.append("not the reference platform")
    listed = Path(path).read_text(encoding="utf-8").split("\n") if Path(path).is_file() else None
    if listed is None or (packages() if installed is None else installed) != [x for x in listed if x]:
        problems.append("the installed packages are not the registered environment")
    return problems


def history(registry, reason):
    """The number of the confirmation attempt that may start now. Stops if none may.

    The caller holds the registry's lock, so no earlier attempt is still running. An
    earlier attempt allows another one only if it never reached the analysis, and only
    with a reason. protocol.md, step 5, lists the admissible reasons.
    """
    log = Path(registry) / "attempts.txt"
    started, ended, analysed = {}, {}, set()
    for line in log.read_text(encoding="utf-8").splitlines() if log.is_file() else []:
        parts = line.split("\t")
        number = re.fullmatch(r"attempt (\d+)", parts[1]) if len(parts) >= 3 else None
        if not number:
            raise SystemExit(f"The attempt history cannot be read: {log}")
        k, event = int(number.group(1)), parts[2]
        if event == "started":
            if k != len(started) + 1 or len(parts) < 5 or not parts[4].startswith("directory /"):
                raise SystemExit(f"The attempt history is out of order: {log}")
            started[k] = parts[4].removeprefix("directory ")
        elif k not in started:
            raise SystemExit(f"The attempt history is out of order: {log}")
        elif event == "analysis started":
            analysed.add(k)
        elif event == "ended" and len(parts) >= 4:
            ended[k] = parts[3]
    for k, directory in started.items():
        if k in analysed or (Path(directory) / "analysis.started").exists():
            raise SystemExit(
                f"Attempt {k} reached the analysis. The confirmation pairs and frames are "
                "not measured again."
            )
        if not Path(directory).is_dir():
            raise SystemExit(
                f"The directory of attempt {k} is missing ({directory}): whether it reached "
                "the analysis cannot be told."
            )
        if ended.get(k, "").startswith("status 0 "):
            raise SystemExit(
                f"Attempt {k} ended without an error and without an analysis: the history "
                "is inconsistent."
            )
    if started and len("".join(reason.split())) < 10:
        raise SystemExit(
            "The confirmation stage has already been started here:\n"
            + "\n".join(f"  attempt {k}: {ended.get(k, 'no end on record')}" for k in started)
            + "\nSet LRC00B_RERUN to the reason (a sentence) only if protocol.md, step 5, "
            "allows another attempt."
        )
    return len(started) + 1


def record(number, commit, registry):
    """Write attempt.txt in the current directory: what this attempt is and what it runs.

    Lists the SHA-256 of every file that run.sh placed here, so that a stage can tell
    whether it runs the files of the recorded commit.
    """
    here = Path.cwd().resolve()
    lines = [f"attempt {number}", f"commit {commit}", f"directory {here}", f"registry {registry}"]
    for path in sorted(here.rglob("*")):
        kept = path.is_file() and not path.is_symlink() and "__pycache__" not in path.parts
        if kept and path.name != "attempt.txt":
            lines.append(f"sha256 {digest(path)}  {path.relative_to(here).as_posix()}")
    Path("attempt.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def attempt(path="attempt.txt"):
    """The attempt record of the current directory, or None if there is none to read."""
    if not Path(path).is_file():
        return None
    out = dict(files={})
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(" ")
        if key == "sha256":
            value, _, name = value.partition("  ")
            out["files"][name] = value
        else:
            out[key] = value
    if not {"attempt", "commit", "directory", "registry"} <= out.keys() or not out["files"]:
        return None
    return out


def intact(found):
    """What differs between an attempt record and the directory it is read in."""
    problems, here = [], Path.cwd().resolve()
    if Path(found["directory"]) != here:
        problems.append("the attempt record belongs to another directory")
    if Path(__file__).resolve().parent != here:
        problems.append("the running code is not the code in the attempt directory")
    changed = [
        name
        for name, value in found["files"].items()
        if not Path(name).is_file() or digest(name) != value
    ]
    if changed:
        problems.append("files differ from the attempt record: " + ", ".join(changed[:5]))
    return problems


def live(found):
    """What is missing for the record to be the attempt that run.sh is running now."""
    registry = Path(found["registry"])
    if not (registry / "lock").is_dir():
        return ["run.sh does not hold the registry lock"]
    log = registry / "attempts.txt"
    starts = [
        line.split("\t")
        for line in (log.read_text(encoding="utf-8").splitlines() if log.is_file() else [])
        if line.split("\t")[2:3] == ["started"]
    ]
    last = starts[-1] if starts else []
    if last[1:2] != [f"attempt {found['attempt']}"] or last[4:5] != [f"directory {found['directory']}"]:
        return ["the registry does not list this attempt as the one in progress"]
    return []


def authorize(step, stage, threads, here=None, installed=None):
    """Refuse to measure confirmation inputs outside an attempt that run.sh is running.

    step is "solo" or "context". The other stages need nothing. here and installed stand
    in for the platform and the package list in tests. The last act is to claim the step:
    a step that was started is never started again in the same attempt.
    """
    if stage != "confirm":
        return
    env, problems = os.environ, []
    if env.get("LRC00B_CONFIRM") != "frozen":
        problems.append("LRC00B_CONFIRM is not set to frozen")
    commit = env.get("LRC_COMMIT", "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or env.get("LRC_DIRTY") != "0":
        problems.append("no clean commit on record")
    found = attempt()
    if found is None:
        problems.append("no attempt record from run.sh")
    else:
        if found["commit"] != commit:
            problems.append("the attempt record is for another commit")
        problems += intact(found) + live(found)
    problems += environment(REGISTERED, here, installed)
    if threads != THREADS[step]:
        problems.append(f"{threads} threads instead of {THREADS[step]}")
    accepted = Path("accept.txt")
    if not accepted.is_file() or accepted.read_text().splitlines()[-1:] != ["ACCEPT yes"]:
        problems.append("the acceptance check has not passed here")
    if step == "context":
        if Path("done.solo").is_file():
            solo_checks("data/confirm_solo_checks.csv", PAIRS["confirm"], "confirm")
        else:
            problems.append("the solo stage has not finished here")
    if problems:
        raise SystemExit(REFUSAL + "; ".join(problems))
    try:
        os.close(os.open(f"claim.{step}", os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except FileExistsError:
        raise SystemExit(REFUSAL + f"the {step} stage was already started in this attempt")


def done(step, stage):
    """Leave a receipt that a confirmation step ran to its end."""
    if stage == "confirm":
        Path(f"done.{step}").write_text("done\n")


if __name__ == "__main__":
    command, *rest = sys.argv[1:]
    if command == "packages":
        print("\n".join(packages()))
    elif command == "preflight":
        manifest()
        found = environment(rest[0])
        if found:
            raise SystemExit("; ".join(found))
    elif command == "history":
        print(history(rest[0], os.environ.get("LRC00B_RERUN", "")))
    elif command == "record":
        record(*rest)
    else:
        raise SystemExit(f"unknown command: {command}")
