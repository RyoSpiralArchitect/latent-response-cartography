"""Offline evidence check, including a second calculation from log probabilities."""

import csv
import gzip
import json
import math
import sys
import tempfile
from collections import Counter
from itertools import product
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel as p
from panel import require
import score
import cases
import recovery

RUN = "b73b0256fdeaa8c78239a1650cbaebf8253c44de"
TREE = "f94e44bc1182b2e813a76473400ef2580bec4484"
RAW = "db8702fa8775bb1881c8d29e7a9c808ef37aecbc62ce38e5f72b03557c173544"
DATA = p.HERE / "data"


def csv_rows(name):
    with (DATA / name).open(newline="") as fp:
        return list(csv.DictReader(fp))


def mass(row):
    x, y = math.exp(float(row["logpx"])), math.exp(float(row["logpy"]))
    require(x + y <= 1 + 1e-12, "probability mass")
    return x, y, max(0, 1 - x - y)


def contribution(a, b):
    return 0 if a == 0 else 0.5 * a * math.log(2 * a / (a + b))


def check_pairs():
    """Rebuild the six paired estimates without the frozen scoring functions."""
    odds = {}
    previous = {}
    pairs = {
        "both_x": "merge_x",
        "both_y": "merge_y",
        "same": "ascii",
        "all_both_x": "all_merge_x",
        "all_both_y": "all_merge_y",
        "au": "aa",
        "uu": "ua",
    }
    with gzip.open(DATA / "readouts.csv.gz", "rt", newline="") as fp:
        for i, row in enumerate(csv.DictReader(fp)):
            k, name, arm = int(row["k"]), row["family"], row["arm"]
            m, o = int(row["m"]), int(row["o"])
            if arm in pairs.values():
                previous[i] = (arm, mass(row))
            elif arm in pairs:
                prev, probs = previous.pop(i - 40)
                require(prev == pairs[arm], "JS pairing")
                # Pool all other outputs. The resulting JS is a lower bound.
                coarse = sum(
                    contribution(a, b) + contribution(b, a)
                    for a, b in zip(probs, mass(row), strict=True)
                )
                require(coarse <= float(row["js"]) + 1e-10, "JS lower bound")
            if arm not in {"merge_x", "merge_y", "both_x", "both_y"}:
                continue
            key = (k, name, arm, m, o)
            entry = odds.setdefault(key, {})
            query = row["query"]
            require(query not in entry, "duplicate query")
            entry[query] = (float(row["logpx"]), float(row["logpy"]))
    require(not previous and len(odds) == 4224, "paired coverage")

    values = []
    counts = Counter()
    for k, name, focus in product(range(132), ("left", "right"), ("x", "y")):
        sides = []
        for prefix in ("merge_", "both_"):
            group = {}
            for m, o in product((1, -1), repeat=2):
                logs = odds[k, name, prefix + focus, m, o]
                L = {q: a - b for q, (a, b) in logs.items()}
                first, second = "ab" if m > 0 else "ba"
                success = L[first] > 0 > L[second]
                unrelated = [L["d" + str(i)] for i in range(8)]
                u, v = unrelated[:4], unrelated[4:]
                if m < 0:
                    u, v = v, u
                hits = sum(a > 0 > b for a, b in zip(u, v, strict=True))
                gap = L[first] - L[second]
                center = median(logs["d" + str(j)][int(focus == "y")] for j in range(8))
                group[m, o] = (
                    success,
                    hits,
                    gap,
                    center,
                    (gap - (sum(u) - sum(v)) / 4) / 2,
                )
            sides.append(group)
        pre, post = sides
        baseline, followup = [
            math.fsum(t[4] for t in group.values()) / 4 for group in sides
        ]
        for key, (r0, c0, gap, d0, _) in pre.items():
            r1, c1, _, d1, _ = post[key]
            counts[int(r0), int(r1)] += 1
            tracked = not r0 and r1 and baseline > 0 and gap > 0
            values.append(
                (
                    d1 - d0,
                    baseline,
                    followup,
                    r1 - r0,
                    r1 - r0 - (c1 - c0) / 4,
                    int(tracked) - int(r0 and not r1),
                )
            )
    require(len(values) == 2112, "comparison count")
    result = json.loads((DATA / "decision.json").read_bytes())
    for i, metric in enumerate(
        [
            "delta_D_logp",
            "before_adjusted",
            "after_adjusted",
            "delta_raw",
            "delta_controlled",
            "net_tracked",
        ]
    ):
        estimate = math.fsum(row[i] for row in values) / 2112
        require(abs(result["metrics"][metric]["mean"] - estimate) < 1e-10, metric)
    primary = next(
        r for r in csv_rows("transitions.csv") if r["comparison"] == "primary"
    )
    for pair, field in [
        ((0, 1), "gain"),
        ((1, 0), "loss"),
        ((1, 1), "kept"),
        ((0, 0), "neither"),
    ]:
        require(counts[pair] == int(primary[field]), field)
    cases_data = csv_rows("cases.csv")
    up = [r for r in cases_data if float(r["D_logp_after"]) > float(r["D_logp_before"])]
    require(
        len(up) == 1398
        and [
            sum(int(r[k]) for r in up)
            for k in ("raw_before", "raw_after", "gain", "loss")
        ]
        == [266, 235, 178, 209],
        "post hoc probability-increase subset",
    )
    print("Pair-level recount from log probabilities", dict(counts))


def check_layout():
    """No repeated sequences. Each tested last ID appears in both roles."""
    seen = set()
    roles = Counter()
    for _, _, batch in p.batches(p.manifest()):
        for key, seq in batch:
            k, _, arm, m, o, q = key
            seen.add(tuple(seq))
            if arm in ("merge_x", "merge_y", "both_x", "both_y"):
                roles[k, arm[-1], m, o, q, seq[-1]] += (
                    1 if arm.startswith("merge") else -1
                )
        if batch[0][0][2] in ("merge_x", "merge_y"):
            for (a, lhs), (b, rhs) in zip(batch[:40], batch[40:], strict=True):
                require(
                    a[3:] == b[3:] and lhs[:-1] == rhs[:-1] and lhs[-1] != rhs[-1],
                    "primary comparison changed more than one token",
                )
    require(len(seen) == 182720, "repeated sequence")
    require(len(roles) == 21120 and not any(roles.values()), "unbalanced last IDs")


def verify():
    hashes = (p.HERE / "evidence.sha256").read_text().splitlines()
    expected_files = {
        "contract.md",
        "measure.py",
        "panel.json",
        "panel.py",
        "score.py",
        "test_panel.py",
        "data/run.json",
        "data/readouts.csv.gz",
        "data/quartets.csv",
        "data/arms.csv",
        "data/decision.json",
        "data/transitions.csv",
        "data/cases.csv",
        "recovery.py",
        "data/recovery.json",
    }
    require(
        len(hashes) == len(expected_files)
        and {r.split(maxsplit=1)[1] for r in hashes} == expected_files,
        "incomplete inventory",
    )
    for row in hashes:
        expected, path = row.split(maxsplit=1)
        require(p.digest(p.HERE / path) == expected, path)
    meta = json.loads((DATA / "run.json").read_bytes())
    require(
        meta["commit"] == RUN
        and meta["tree"] == TREE
        and meta["readouts_sha256"] == RAW,
        "run pin",
    )
    require(p.digest(p.HERE.parent / "lrc00b/requirements.lock") == p.LOCK, "lock")
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "score"
        result = score.score(DATA, out)
        cases.export(DATA, out / "cases.csv")
        recovery.export(out / "cases.csv", out / "recovery.json")
        for file in sorted(out.iterdir()):
            require((DATA / file.name).read_bytes() == file.read_bytes(), file.name)
    check_layout()
    check_pairs()
    print(
        "LRC-02",
        meta["rows"],
        "rows, all frozen summaries reproduced, support",
        result["support"],
    )


if __name__ == "__main__":
    verify()
