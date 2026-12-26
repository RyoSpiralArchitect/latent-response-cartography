"""Replay without a model and recover the answers from the demonstration IDs."""

import csv
import gzip
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cross
from cross import base, require
import analyze
import directions

COMMIT = "ed33ecff242b3913abfbc82907c6dac5133627f5"
TREE = "1bbac1ca286248beca1e9774946e6ebf0c3c8d01"
RAW = "c13c580ee505207b534ef389e6d9edb8b452bdb6838cf41b7fb5439197f35bcc"
DATA = cross.HERE / "data"


def inventory():
    expected = {
        "contract.md",
        "frames.json",
        "cross.py",
        "collect.py",
        "analyze.py",
        "test_cross.py",
        "../lrc02/panel.py",
        "../lrc02/score.py",
        "../lrc02/measure.py",
        "data/run.json",
        "data/readouts.csv.gz",
        "data/cells.csv",
        "data/summary.json",
        "directions.py",
        "data/directions.csv",
    }
    for line in (cross.HERE / "evidence.sha256").read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        require(name in expected and base.digest(cross.HERE / name) == sha, name)
        expected.remove(name)
    require(not expected, "missing files")
    meta = json.loads((DATA / "run.json").read_bytes())
    require(
        (meta["commit"], meta["tree"], meta["readouts_sha256"]) == (COMMIT, TREE, RAW),
        "run pin",
    )
    require(
        base.digest(cross.HERE.parent / "lrc00b/requirements.lock") == base.LOCK, "lock"
    )


def coarse(row):
    x, y = math.exp(float(row["logpx"])), math.exp(float(row["logpy"]))
    require(x + y <= 1 + 1e-12, "probability mass")
    return x, y, max(0, 1 - x - y)


def check_js(p, q):
    # Pool all outputs except X and Y. This gives a lower bound only.
    bound = 0.0
    for a, b in zip(coarse(p), coarse(q), strict=True):
        if a:
            bound += 0.5 * a * math.log(2 * a / (a + b))
        if b:
            bound += 0.5 * b * math.log(2 * b / (a + b))
    require(bound <= float(q["js"]) + 1e-10, "JS lower bound")


def answer(seq):
    # Use the actual 6-ID demonstrations, including their order. A novel
    # connector in 'single' inherits the sole mapping shown for that key.
    k, t = seq[-2:]
    examples = [seq[i : i + 3] for i in range(0, len(seq) - 2, 6)]
    matches = [z for u, v, z in examples if (u, v) == (k, t)]
    if not matches:
        require(len(examples) == 4, "novel query in eight examples")
        matches = [z for u, v, z in examples if u == k]
    require(len(matches) == 2 and len(set(matches)) == 1, "ambiguous mapping")
    return matches[0]


def recount(report):
    """Use log probabilities, not the scorer's logit margins or label function."""
    counts = Counter()
    both = Counter()
    hits = {}
    seen = set()
    with gzip.open(DATA / "readouts.csv.gz", "rt", newline="") as fp:
        raw = csv.DictReader(fp)
        for x, y, batch in cross.batches(cross.manifest()):
            rows = []
            for key, seq in batch:
                seen.add(tuple(seq))
                row = next(raw)
                require(
                    tuple(row[c] for c in base.COLUMNS[:6]) == tuple(map(str, key)),
                    "row key",
                )
                rows.append(row)
            for p, q in zip(rows[:40], rows[40:], strict=True):
                check_js(p, q)
            for start in range(0, 40, 10):
                frame, name, tag, m, o, _ = batch[start][0]
                task, first, _ = tag.split("_")
                two = []
                top = []
                sham = [True] * 4
                for bridge, idx in (("p", start), ("q", start + 40)):
                    targets = [answer(batch[idx + i][1]) for i in (0, 1)]
                    require(set(targets) == {x, y}, "pair of answers")

                    def correct(i, j):
                        gap = float(rows[idx + i]["logpx"]) - float(
                            rows[idx + i]["logpy"]
                        )
                        return gap > 0 if targets[j] == x else gap < 0

                    two.append(correct(0, 0) and correct(1, 1))
                    top.append(
                        all(int(rows[idx + i]["top"]) == targets[i] for i in (0, 1))
                    )
                    for i in range(4):
                        sham[i] &= correct(2 + i, 0) and correct(6 + i, 1)
                    if task == "single":
                        condition = (
                            "matched"
                            if batch[idx][1][1] == batch[idx][1][-1]
                            else "swapped"
                        )
                        counts[name, task, condition] += two[-1]
                        counts[name, task, "top_" + condition] += top[-1]
                        hits[name, frame, m, o, bridge, condition] = (
                            two[-1],
                            batch[idx][1],
                        )
                if task != "single":
                    counts[name, task, "four"] += all(two)
                    counts[name, task, "four_top"] += all(top)
                    counts[name, task, "sham_four"] += sum(sham)
                    both[name, task, frame, first, o] += all(two)
        require(next(raw, None) is None and len(seen) == 84480, "unique input count")
    for (name, frame, m, o, bridge, condition), (hit, a) in hits.items():
        if condition == "matched":
            miss, b = hits[name, frame, m, o, bridge, "swapped"]
            require(
                [i for i in range(26) if a[i] != b[i]] == [1, 7, 13, 19],
                "matched contrast",
            )
            counts[name, "single", "gain"] += hit and not miss
            counts[name, "single", "loss"] += miss and not hit
    require(len(hits) == 2816 and len(both) == 1408, "paired coverage")
    for (name, task, *_), n in both.items():
        counts[name, task, "both_assignments"] += n == 2
    for (name, task, field), n in counts.items():
        require(report[name][task][field] == n, f"{name}, {task}, {field}")
    print(
        "Recount from displayed examples and log probabilities passed",
        len(counts),
        "totals",
    )


def check_directions():
    # Use scores from the frozen pipeline to check the later ordering count.
    expected = Counter()
    with (DATA / "cells.csv").open(newline="") as fp:
        for row in csv.DictReader(fp):
            if row["task"] == "single":
                continue
            ordered = min(float(row["p_s"]), float(row["q_s"])) > 0
            require(int(row["four"]) <= ordered, "four implies both directions")
            expected[row["kind"], row["task"]] += ordered
    with (DATA / "directions.csv").open(newline="") as fp:
        for row in csv.DictReader(fp):
            require(
                expected.pop((row["kind"], row["task"])) == int(row["ordered"]),
                "order count",
            )
    require(not expected, "missing directions")


def verify():
    inventory()
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "score"
        result = analyze.analyze(DATA, out)
        directions.export(DATA / "readouts.csv.gz", out / "directions.csv")
        for name in ("cells.csv", "summary.json", "directions.csv"):
            require((out / name).read_bytes() == (DATA / name).read_bytes(), name)
    check_directions()
    recount(result)
    print("LRC-02X", cross.ROWS, "distinct inputs, all summaries reproduced")


if __name__ == "__main__":
    verify()
