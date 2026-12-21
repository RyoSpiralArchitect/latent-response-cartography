"""Independent per-example reconstruction of the signs, statistics and decision."""

import csv
import gzip
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heads
from heads import require

ROOT = heads.HERE.parent


def compare_parents(folder):
    """Match original row keys, with no reliance on cached batch permutations."""
    clean = {}
    final = {}
    with gzip.open(folder / "readouts.csv.gz", "rt", newline="") as fp:
        for r in csv.reader(fp):
            if r[0] == "panel":
                continue
            key = tuple(r[1:7])
            require(key not in clean, "duplicate H key")
            clean[key] = float(r[7]), int(r[8])
            if r[0] != "four_keys":
                final[key] = float(r[10]), int(r[11])
    worst = 0.0
    counts = Counter()
    for parent in ("lrc03b", "lrc03c", "lrc03i"):
        table = final if parent == "lrc03i" else clean
        with gzip.open(ROOT / parent / "data/readouts.csv.gz", "rt", newline="") as fp:
            rd = csv.reader(fp)
            cols = next(rd)
            ix, jx = map(
                cols.index, ("T_lo", "T_top") if parent == "lrc03i" else ("lo", "top")
            )
            for r in rd:
                key = tuple(r[:6])
                if key not in table or (parent == "lrc03i" and r[7] != "3"):
                    continue
                lo, top = table.pop(key)
                worst = max(worst, abs(lo - float(r[ix])))
                require(top == int(r[jx]), "parent top ID")
                counts[parent] += 1
    require(not clean and not final and worst <= 1e-8, "parent log odds or coverage")
    require(counts == dict(lrc03b=14080, lrc03c=28160, lrc03i=14080), "parent counts")
    print(
        "Matched 42,240 clean and 14,080 block-3 terminal rows. Maximum log odds error",
        worst,
    )


def answer(seq):
    # All gate panels put one key and four spacers before each ending.
    # Locate the repeated ID by matching to example slots, without the gap label.
    query = set(seq[80:85])
    match = [
        seq[j + 6]
        for j in range(0, 80, 10)
        if seq[j + 5] == seq[-1] and query.intersection(seq[j : j + 5])
    ]
    require(len(set(match)) <= 1, "contradictory answers")
    return match[0] if match else None


def signed(query, targets, x, mode):
    values = [float(q[mode + "_lo"]) for q in query]

    # Arrange task contrasts with the demonstrated X on the left.
    def delta(i, j):
        return (values[i] - values[j]) / 2

    ab = 1 if targets[0] == x else -1
    if targets[2] is not None:
        cd = 1 if targets[2] == x else -1
        return (ab * delta(0, 1) + cd * delta(2, 3)) / 2
    reference = math.fsum(delta(j, j + 4) for j in range(2, 6)) / 4
    return ab * (delta(0, 1) - reference)


def events(acc, query, targets, x, mode):
    for r, token in zip(query, targets, strict=True):
        if token is None:
            continue
        lo = float(r[mode + "_lo"])
        lead = int(r[mode + "_top"])
        v = float(r["clean_lo"])
        baseline = int(r["clean_top"])
        opposite = (lo > 0 and v < 0) or (lo < 0 and v > 0)
        acc["n"] += 1
        acc["hits"] += lead == token
        acc["correct"] += lo > 0 if token == x else lo < 0
        acc["flipped"] += opposite
        acc["changed"] += lead != baseline
        acc["unchanged"] += lead == baseline and not opposite and lo != 0 and v != 0
        acc["ties"] += lo == 0 or lead == -1
        if r[mode + "_js"]:
            acc["sum_js"] += float(r[mode + "_js"])


def reconstruct(folder):
    values = defaultdict(list)
    counts = defaultdict(Counter)
    plans = heads.plans()
    with gzip.open(folder / "readouts.csv.gz", "rt", newline="") as fp:
        rows = csv.DictReader(fp)
        for panel in heads.PANELS:
            for x, y, batch in heads.batches(panel, plans[panel]):
                for i in range(0, 80, 10):
                    group = batch[i : i + 10]
                    observed = [next(rows) for _ in group]
                    targets = [answer(seq) for _, seq in group]
                    require(set(targets[:2]) == {x, y}, "first group")
                    four = panel == "four_keys"
                    require(not four or set(targets[2:4]) == {x, y}, "second group")
                    require(set(targets[4 if four else 2 :]) == {None}, "unseen keys")
                    for r, (ident, seq) in zip(observed, group, strict=True):
                        require(
                            list(r.values())[:7] == list(map(str, (panel, *ident))),
                            "row ID",
                        )
                    unit = ident[0] // 2
                    for mode in heads.stages(panel):
                        values[panel, unit, mode].append(
                            signed(observed, targets, x, mode)
                        )
                        events(counts[panel, mode], observed, targets, x, mode)
        require(next(rows, None) is None, "trailing observations")
    return {k: mean(v) for k, v in values.items()}, counts


def check_tables(folder, values, counts):
    modes = set(counts)
    with (folder / "behavior.csv").open(newline="") as fp:
        for r in csv.DictReader(fp):
            key = r["panel"], r["mode"]
            modes.remove(key)
            c = counts[key]
            for label in (
                "n",
                "hits",
                "correct",
                "flipped",
                "changed",
                "unchanged",
                "ties",
            ):
                require(c[label] == int(r[label]), "behavior " + label)
            if r["JS"]:
                require(abs(c["sum_js"] / c["n"] - float(r["JS"])) < 1e-10, "JS")
    require(not modes, "behavior coverage")
    units = set(values)
    with (folder / "units.csv").open(newline="") as fp:
        for r in csv.DictReader(fp):
            key = r["panel"], int(r["unit"]), r["mode"]
            units.remove(key)
            ref = "soft64" if r["mode"] == "h_soft64" else "clean"
            expected = values[key]
            drop = (values[*key[:2], ref] - expected) / 2
            require(
                abs(expected - float(r["J"])) < 1e-10
                and abs(drop - float(r["E"])) < 1e-10,
                "unit effect",
            )
    require(not units, "unit coverage")
    with (folder / "single.csv").open(newline="") as fp:
        rows = [r for r in csv.DictReader(fp) if r["view"] == "odds"]
    for row in rows:
        center = mean(values["four_keys", k, row["mode"]] for k in range(22))
        require(abs(center - float(row["signed_mean"])) < 1e-10, "single-list mean")
    return rows


def decision(folder, values, result):
    # Largest drop on near equals smallest signed score.
    choice = min(
        range(8), key=lambda h: mean(values["near", k, "h" + str(h)] for k in range(22))
    )
    require(choice == result["selected"], "selected head")
    rng = random.Random(2243)
    draws = [rng.choices(range(22), k=22) for _ in range(20000)]
    metrics = defaultdict(list)
    for k in range(22):

        def j(m):
            return values["four_keys", k, m]

        selected = j("h" + str(choice))
        metrics["J_clean"].append(j("clean"))
        metrics["all_above_half"].append(-j("all") / 2)
        metrics["selected_above_half"].append(-selected / 2)
        metrics["selected_minus_rest"].append((j("rest") - selected) / 2)
    failed = []
    for name, v in metrics.items():
        sampled = sorted(sum(v[i] for i in draw) / 22 for draw in draws)
        expected = result["estimates"][name]
        for field, val in (
            ("estimate", mean(v)),
            ("low", sampled[499]),
            ("high", sampled[19499]),
        ):
            require(abs(expected[field] - val) < 1e-10, "decision " + field)
        if sampled[499] <= 0:
            failed.append(name)
    require(
        failed == result["failed"] and (not failed) == result["support"], "decision"
    )
    print("All head effects, behavior, development choice and primary bounds checked.")


def audit(folder, result):
    compare_parents(folder)
    values, counts = reconstruct(folder)
    rows = check_tables(folder, values, counts)
    with (ROOT / "lrc03c/data/single.csv").open(newline="") as fp:
        old = next(
            r
            for r in csv.DictReader(fp)
            if r["view"] == "odds" and r["task"] == "opposed" and r["gap"] == "4"
        )
    current = next(r for r in rows if r["mode"] == "clean")
    for field in ("correct", "ties", "wrong", "both_points", "two_list_points"):
        require(current[field] == old[field], "C agreement " + field)
    decision(folder, values, result)


def check_quartets(folder):
    """Use demonstrated answers and log p to check the four-list interactions.

    For H the source is the corresponding logit difference for each exchange.
    This check does not use a formula for the sign of a state number.
    """
    lookup = {}
    for x, y, batch in heads.matched.batches(heads.matched.manifest()):
        for ident, seq in batch:
            if ident[1] == "opposed" and ident[-1] in ("a", "b", "c", "d"):
                target = answer(seq)
                require(target in (x, y), "missing target")
                lookup[tuple(map(str, ident))] = 1 if target == x else -1
    require(len(lookup) == 45056, "target dictionary")
    saved = defaultdict(dict)
    for source, path in (("C", ROOT / "lrc03c/data"), ("H", folder)):
        with gzip.open(path / "readouts.csv.gz", "rt", newline="") as fp:
            rd = csv.reader(fp)
            header = next(rd)
            ix = {name: i for i, name in enumerate(header)}
            for row in rd:
                if source == "H" and row[0] != "four_keys":
                    continue
                key = tuple(row[1:7] if source == "H" else row[:6])
                if key not in lookup:
                    continue
                k, task, tag, ab, cd, label = key
                gap, order, t = tag.split("_")
                for mode in heads.stages("four_keys") if source == "H" else ("clean",):
                    if source == "H":
                        value = float(row[ix[mode + "_lo"]])
                        top = int(row[ix[mode + "_top"]])
                    else:
                        value = float(row[ix["logpx"]]) - float(row[ix["logpy"]])
                        top = int(row[ix["top"]])
                    saved[source, gap, mode, k, order, ab, cd][t, label] = (
                        lookup[key] * value,
                        (value > 0) - (value < 0),
                        top,
                    )
    count = 0
    with (folder / "quartets.csv").open(newline="") as fp:
        for r in csv.DictReader(fp):
            prefix = tuple(r[t] for t in ("source", "gap", "mode", "frame", "order"))
            group = int(r["group"])
            tuples = [
                saved[*prefix, *(str(i), r["other"])[:: 1 - 2 * group]]
                for i in range(4)
            ]
            require(all(len(s) == 8 for s in tuples), "quartet rows")
            agreed = [
                mean(v[0] for (_, q), v in s.items() if q in ("ab", "cd")[group])
                for s in tuples
            ]
            same = all(len({s[z][1:] for s in tuples}) == 1 for z in tuples[0])
            binary = {v[1] for s in tuples for v in s.values()}
            winners = {v[2] for s in tuples for v in s.values()}
            fixed = len(binary) == 1 and 0 not in binary
            require(
                abs(float(r["interaction"]) - mean(agreed)) < 1e-10,
                "interaction from examples",
            )
            for name, value in (
                ("positive", mean(agreed) > 0),
                ("all_correct", min(agreed) > 0),
                ("unchanged", same),
                ("fixed_choice", fixed),
                ("fixed_both", fixed and len(winners) == 1 and -1 not in winners),
            ):
                require(int(r[name]) == value, "quartet " + name)
            count += 1
    require(count == 704 * (4 + len(heads.stages("four_keys"))), "quartet count")
    check_stable(folder, saved)
    print("Signed interactions and unchanged subsets checked in", count, "quartets.")


def check_stable(folder, saved):
    """Independently recover the common subset, without any condition flags."""
    all_states = defaultdict(list)
    modes = ("clean", "h7", "h2", "rest", "all", "terminal")
    for (source, gap, mode, k, order, ab, cd), qs in saved.items():
        if source != "H" or mode not in modes:
            continue
        all_states[k, order, 0, cd].append((mode, qs))
        all_states[k, order, 1, ab].append((mode, qs))
    require(len(all_states) == 704, "stable design")
    with (folder / "stable.csv").open(newline="") as fp:
        expected = {
            (r["frame"], r["order"], int(r["group"]), r["other"]): r
            for r in csv.DictReader(fp)
        }
    common = 0
    for key, states in all_states.items():
        require(len(states) == 24, "four placements at six conditions")
        alternatives = defaultdict(set)
        for mode, qs in states:
            for z, c in qs.items():
                alternatives[z].add(c[1:])
        if not all(len(variants) == 1 for variants in alternatives.values()):
            continue
        common += 1
        row = expected.pop(key)
        constant = len(set.union(*alternatives.values())) == 1
        require(int(row["constant"]) == constant, "constant leaders")
        target = ("ab", "cd")[key[2]]
        for mode in modes:
            v = [
                entry[0]
                for src, qs in states
                if src == mode
                for (_, name), entry in qs.items()
                if name in target
            ]
            require(
                len(v) == 16 and abs(mean(v) - float(row[mode])) < 1e-10,
                "stable contrast",
            )
    require(not expected, "unexpected stable records")
    print("Jointly unchanged query groups recovered independently", common)
