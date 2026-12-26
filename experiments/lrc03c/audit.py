"""Independent check from the positions that differ and answers shown in the prompts."""

import csv
import gzip
import random
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matched as p
from matched import require


def observations(folder, one):
    with gzip.open(folder / "readouts.csv.gz", "rt", newline="") as fp:
        reader = csv.reader(fp)
        next(reader)
        layouts = {}
        answers = {}
        data = {}
        for x, y, batch in p.batches(p.manifest()):
            for key, seq in batch:
                k, task, tag, u, v, label = key
                gap, order, t = tag.split("_")
                r = next(reader)
                idx = u, v
                layouts[idx] = seq[:80]
                if label in "abcd":
                    token = seq[84 - int(gap)]
                    (correct,) = [
                        seq[j + 6]
                        for j in range(0, 80, 10)
                        if token in seq[j : j + 5] and seq[j + 5] == seq[-1]
                    ]
                    require(correct in (x, y), "demonstrated answer")
                    answers[idx, t, label] = correct
                data[idx, t, label] = float(r[7]) - float(r[8]), int(r[11])
            if len(layouts) < 16:
                continue
            for state in layouts:
                for view in ("odds", "choice", "top"):
                    points = []
                    bucket = one[task, int(gap), view]
                    for labels in ("ab", "cd"):
                        total = 0.0
                        for t in "pq":
                            for name in labels:
                                logdiff, leader = data[state, t, name]
                                if view == "odds":
                                    value = logdiff
                                elif view == "choice":
                                    value = (logdiff > 0) - (logdiff < 0)
                                else:
                                    value = (leader == x) - (leader == y)
                                total += (
                                    value if answers[state, t, name] == x else -value
                                )
                        bucket["signed_sum"] += total / 4
                        bucket[
                            "correct" if total > 0 else "wrong" if total < 0 else "ties"
                        ] += 1
                        points.append(1 if total > 0 else 0 if total < 0 else 0.5)
                    bucket["both_points"] += points[0] * points[1]
            n = 0
            for a, b in combinations(layouts, 2):
                moved = [j for j in range(80) if layouts[a][j] != layouts[b][j]]
                if len(moved) != 4:
                    continue
                (pos,) = {i % 10 for i in moved}
                require(pos in (4 - int(gap), 6), "only keys or answers can differ")
                mode = "answers" if pos == 6 else "keys"
                for t in "pq":
                    changed = "".join(
                        i for i in "abcd" if answers[a, t, i] != answers[b, t, i]
                    )
                    require(changed in ("ab", "cd"), "one target pair")
                    if t == "p":
                        target = changed
                    else:
                        require(target == changed, "same pair for both endings")
                left, right = (a, b) if answers[a, "p", target[0]] == x else (b, a)
                n += 1
                yield (
                    (k, task, int(gap), order, mode, left, right),
                    calc(x, answers, data, left, right, target),
                )
            require(n == 32, "32 edges in a four-dimensional binary layout")
            layouts, answers, data = {}, {}, {}
        require(not data and next(reader, None) is None, "unconsumed inputs")


def calc(x, answers, data, left, right, target):
    other = "cd" if target == "ab" else "ab"
    stats = Counter()
    u = []
    u_opposite = []
    v = []
    centered = []
    control = []
    distant = []
    moves = []
    correct = defaultdict(list)
    winners = defaultdict(list)
    aligned = []
    for t in "pq":
        diff = {
            label: data[left, t, label][0] - data[right, t, label][0]
            for label in p.QUERIES
        }
        lead, follow = sorted(target, key=lambda a: answers[left, t, a] != x)
        h = sum(diff[a] for a in other) / 2
        h2 = sum(diff[a] for a in target) / 2
        z = sum(diff[a] for a in p.QUERIES[4:]) / 6
        centered.extend((diff[lead] > h, diff[follow] < h))
        control.append(min(diff[a] for a in other) < h2 < max(diff[a] for a in other))
        distant.extend((diff[lead] > z, diff[follow] < z))
        moves.extend((diff[lead] > 0, diff[follow] < 0))
        u.append((diff[lead] - diff[follow]) / 4)
        u_opposite.append(
            (diff[target[0]] - diff[target[1]]) * (1 if t == "p" else -1) / 4
        )
        v.append(abs(diff[other[0]] - diff[other[1]]) / 4)
        for side in (left, right):
            xk, yk = sorted(target, key=lambda a: answers[side, t, a] != x)
            aligned.append(data[side, t, xk][0] > data[side, t, yk][0])
            correct[side].extend((data[side, t, xk][0] > 0, data[side, t, yk][0] < 0))
            winners[side].extend(
                data[side, t, label][1] == answers[side, t, label] for label in target
            )
        for keys, prefix in ((target, "target"), (other, "other")):
            for a in keys:
                la, ta = data[left, t, a]
                lb, tb = data[right, t, a]
                stats[prefix + "_choice"] += int((la > 0, la < 0) != (lb > 0, lb < 0))
                stats[prefix + "_top"] += int(ta != tb)
    stats.update(
        dict(
            target_u=mean(u),
            other_abs_u=mean(v),
            advantage=mean(u) - mean(v),
            opposite_u=mean(u_opposite),
            adjusted=int(all(centered)),
            adjusted_other=int(all(control)),
            adjusted_unseen=int(all(distant)),
            move=int(all(moves)),
            toward=sum(moves),
            B=int(all(aligned)),
            four=sum(all(w) for w in correct.values()),
            four_top=sum(all(w) for w in winners.values()),
            hits=sum(map(sum, winners.values())),
            pair_hits=sum(map(sum, correct.values())),
        )
    )
    for label, a, b in (
        ("log", sum(map(abs, u)), sum(v)),
        ("choice", stats["target_choice"], stats["other_choice"]),
        ("top", stats["target_top"], stats["other_top"]),
    ):
        stats["correct_" + label] = (int(a > b) + int(a >= b)) / 2
    return stats


def audit(folder, result):
    with (folder / "switches.csv").open(newline="") as fp:
        observed = {
            (
                int(r["k"]),
                r["task"],
                int(r["gap"]),
                r["order"],
                r["mode"],
                (int(r["ab_plus"]), int(r["cd_plus"])),
                (int(r["ab_minus"]), int(r["cd_minus"])),
            ): r
            for r in csv.DictReader(fp)
        }
    require(len(observed) == 22528, "switch count")
    original = list(observed.values())
    quantities = defaultdict(list)
    silent = defaultdict(Counter)
    one = defaultdict(Counter)
    for index, rec in observations(folder, one):
        row = observed.pop(index)
        for name, value in rec.items():
            require(abs(float(row[name]) - value) < 1e-10, "independent value " + name)
        frame, task, d, order, mode, _, _ = index
        choice = rec["target_choice"] + rec["other_choice"]
        top = rec["target_top"] + rec["other_top"]
        for key, z in (("top", top), ("choice", choice), ("both", top + choice)):
            if not z:
                s = silent[task, d, mode]
                s["same_" + key] += 1
                s["log_points_same_" + key] += rec["correct_log"]
        if d == 4 and mode == "keys":
            unit = frame // 2
            quantities[unit, task].append(rec)
    require(not observed, "missing switches")
    with (folder / "summaries.csv").open(newline="") as fp:
        for r in csv.DictReader(fp):
            s = silent[r["task"], int(r["gap"]), r["mode"]]
            for variant in ("choice", "top", "both"):
                for key in ("same_", "log_points_same_"):
                    require(
                        s[key + variant] == float(r[key + variant]), "unchanged subsets"
                    )
    with (folder / "single.csv").open(newline="") as fp:
        for row in csv.DictReader(fp):
            counter = one.pop((row["task"], int(row["gap"]), row["view"]))
            for label in ("correct", "ties", "wrong", "both_points"):
                require(float(row[label]) == counter[label], "single mapping " + label)
            require(
                abs(float(row["signed_mean"]) - counter["signed_sum"] / 2816) < 1e-10,
                "mean agreement",
            )
            if row["view"] == "odds":
                target = sum(
                    float(r["correct_log"])
                    for r in original
                    if r["task"] == row["task"]
                    and r["gap"] == row["gap"]
                    and r["mode"] == "keys"
                )
                require(float(row["two_list_points"]) == target, "changed group")
    require(not one, "single-list coverage")
    values = defaultdict(list)
    for k in range(22):
        a, b = quantities[k, "opposed"], quantities[k, "parallel"]
        require(len(a) == len(b) == 64, "unit")
        values["advantage"].append(mean(w["advantage"] for w in a))
        values["blind_excess"].append(mean(w["correct_log"] for w in a) - 0.5)
        values["adjusted_difference"].append(
            mean(w["adjusted"] - w["adjusted_other"] for w in a)
        )
        values["ending_interaction"].append(
            mean(w["target_u"] for w in a) - mean(w["opposite_u"] for w in b)
        )
    passed = True
    for name, v in values.items():
        rng = random.Random(2233)
        bootstrap = sorted(mean(rng.choices(v, k=22)) for _ in range(20000))
        for key, z in (
            ("estimate", mean(v)),
            ("low", bootstrap[499]),
            ("high", bootstrap[19499]),
        ):
            require(abs(result["estimates"][name][key] - z) < 1e-10, name + " " + key)
        passed = passed and bootstrap[499] > 0
    require(passed == result["support"], "verdict")
    print(
        "All 22,528 changes recovered from example IDs. Independent log p and interval checks passed."
    )
