"""LRC-00-B: what must hold before the confirmation pairs or frames are measured.

Standard library only, so that selftest.py can exercise it without the model packages.
The design constants are here once. solo.py, context.py and analyze.py read them.
"""

import csv
import hashlib
import math
import os
import platform
import re
from pathlib import Path

FAMILIES = ["C1", "C2", "C3", "K1", "K2", "K3", "O1", "O2"]
FRAME_SEED = {"explore": 31000, "confirm": 62000, "smoke": 90000}
PAIRS = {"explore": 256, "confirm": 512, "smoke": 8}
SAMPLES = {"explore": 8, "confirm": 8, "smoke": 2}
THREADS = {"solo": 3, "context": 16}
BATCH = 32  # pairs per forward pass in the solo stage, as in swap.py
TOLERANCE = 1e-9  # FP64, largest absolute difference in probability
CONFIRM_SHA256 = "02e6cfec6e54c05568891bfdcdaa46ce2d971bf107f7209d2328a5257097111d"
REFERENCE = ("Linux", "x86_64", "3", "12")


def manifest(path="confirm_ids.csv"):
    """The committed confirmation pairs, after checking the file's digest and its order."""
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != CONFIRM_SHA256:
        raise SystemExit("confirm_ids.csv is not the committed list")
    rows = list(csv.DictReader(raw.decode("utf-8").splitlines()))
    if [r["pair"] for r in rows] != [str(k) for k in range(PAIRS["confirm"])]:
        raise SystemExit("confirm_ids.csv: the pair numbers are not 0 to 511 in order")
    return [(int(r["a"]), int(r["b"])) for r in rows]


def solo_checks(path, pairs):
    """The solo stage's full-swap checks: the largest difference per precision.

    Stops unless there is one finite row per forward pass and precision, and unless the
    FP64 rows are inside the tolerance. The FP32 rows are reported, not judged.
    """
    with Path(path).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    seen = sorted((int(r["precision"]), int(r["batch"])) for r in rows)
    if seen != [(p, b) for p in (32, 64) for b in range(math.ceil(pairs / BATCH))]:
        raise SystemExit("solo checks: a forward pass is missing or repeated")
    worst = {}
    for precision in (32, 64):
        values = [float(r["reverse_max_abs"]) for r in rows if int(r["precision"]) == precision]
        if not all(math.isfinite(x) for x in values):
            raise SystemExit("solo checks: a value is not finite")
        worst[precision] = max(values)
    if not worst[64] <= TOLERANCE:
        raise SystemExit(f"the FP64 solo check failed: {worst[64]:.1e}")
    return worst


def authorize(step, stage, threads, here=None):
    """Refuse to measure confirmation inputs unless run.sh started this attempt.

    step is "solo" or "context". The other stages need nothing. here stands in for the
    platform in tests.
    """
    if stage != "confirm":
        return
    env, problems = os.environ, []
    if env.get("LRC00B_CONFIRM") != "frozen":
        problems.append("LRC00B_CONFIRM is not set to frozen")
    commit = env.get("LRC_COMMIT", "")
    if not re.fullmatch(r"[0-9a-f]{40}", commit) or env.get("LRC_DIRTY") != "0":
        problems.append("no clean commit on record")
    record = Path("attempt.txt")
    if not record.is_file() or f"commit {commit}" not in record.read_text().splitlines():
        problems.append("no attempt record from run.sh for this commit")
    if here is None:
        here = (platform.system(), platform.machine(), *platform.python_version_tuple()[:2])
    if tuple(here) != REFERENCE:
        problems.append("not the reference platform")
    if threads != THREADS[step]:
        problems.append(f"{threads} threads instead of {THREADS[step]}")
    if any(Path("data").glob(f"confirm_{step}*")):
        problems.append(f"the {step} stage already has output here")
    if step == "context":
        if Path("data/confirm_solo_checks.csv").is_file():
            solo_checks("data/confirm_solo_checks.csv", PAIRS["confirm"])
        else:
            problems.append("the solo stage has not run here")
    if problems:
        raise SystemExit(
            "The confirmation stage runs once, from run.sh, after the freeze: "
            + "; ".join(problems)
        )
