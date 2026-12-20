"""Recompute the LRC-00 claims and the LRC-00-B figures from the archived CSVs.

No model or packages.
"""

import contextlib
import csv
import hashlib
import io
import json
import math
import sys
import tempfile
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "lrc00"
FOLLOW = ROOT.parent / "lrc00b"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def data(name, size):
    with (ROOT / "data" / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == size, f"row count: {name}")
    return rows


def check_archive(root=ROOT, count=27):
    names = set()
    for line in (root / "evidence.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(name not in names, name)
        names.add(name)
        require(
            hashlib.sha256((root / name).read_bytes()).hexdigest() == digest,
            f"evidence changed: {name}",
        )
    require(len(names) == count, f"evidence inventory: {root.name}")
    print(f"Checked {len(names)} files in {root.name}")


def geometry():
    expected = {
        0: (46.289, 47.300),
        1000: (39.667, 45.039),
        8000: (1.965, 47.836),
        32000: (1.098, 45.137),
        143000: (1.126, 44.356),
    }
    for step, target in expected.items():
        obs = data(f"{step}_paired", 5696)
        require(
            len({(r["family"], r["condition"], r["r"], r["i"]) for r in obs})
            == len(obs),
            f"paired sample keys {step}",
        )
        checks = data(f"{step}_checks", 13)
        require(
            all(float(r["masked_max_abs"]) < 0.002 for r in checks), "masked controls"
        )
        layer = data(f"{step}_layers", 534)
        pr = {
            r["condition"]: float(r["centered_pr"])
            for r in layer
            if r["family"] == "iso" and r["r"] == "1" and r["layer"] == "3"
        }
        got = tuple(round(pr[c], 3) for c in ("solo", "bos"))
        require(got == target, f"PR at step {step}: {got}")
        print(f"step {step:6}  PR solo / BOS   {got}")
    prefixes = data("prefix", 1752)
    for cond, gap, count, value in [
        ("solo", "", 4, 1.13),
        ("bos", "1", 4, 43.91),
        ("bos", "0", 4, 43.84),
        ("token", "1", 128, 1.06),
    ]:
        vals = [
            float(r["centered_pr"])
            for r in prefixes
            if (r["layer"], r["cond"], r["gap"]) == ("3", cond, gap)
        ]
        require(
            len(vals) == count and round(median(vals), 2) == value,
            f"prefix {cond} {gap}",
        )
    outlier = [
        float(r["centered_pr"])
        for r in prefixes
        if (r["layer"], r["token"], r["gap"]) == ("3", "13", "1")
    ]
    print(f"ID 13 across four batches   {min(outlier):.3f} .. {max(outlier):.3f}")
    pc = data("pc_test", 3072)
    require(
        all(
            round(float(r["train_fraction"]) * 100, 2) == 94.23
            for r in pc
            if r["layer"] == "3"
        ),
        "layer 3 PC1 explained variance",
    )
    require(
        all(float(r["js"]) < 1e-8 for r in pc if r["mode"] == "identity"),
        "identity patch",
    )
    return {r["token"] for r in obs + pc if r["token"]}


def exchange(used):
    def endpoint(name, size):
        rows = data(name, size)
        result = {
            (r["condition"], r["mode"], r["pair"]): r
            for r in rows
            if float(r["t"]) == 1
        }
        require(len(result) == 1024, "incomplete endpoint panel")
        return result

    fp32 = endpoint("swap", 9216)
    fp64 = endpoint("double", 2048)

    def near_a(r):
        return float(r["js_a"]) < float(r["js_b"])

    top_changes = 0
    for key, r in fp64.items():
        low = fp32[key]
        require(
            (r["a"], r["b"]) == (low["a"], low["b"]),
            "different pairs across precisions",
        )
        require(
            near_a(r) == near_a(low) == (key[1] == "pc1"), f"nearest endpoint {key}"
        )
        require(float(r["js_a"]) != float(r["js_b"]), "tied distances")
        top_changes += r["top"] != low["top"]
    require(top_changes == 1, "FP32 vs FP64 top-1")
    for mode, expected in [
        ("pc1", (0.01177, 0.40358, 211, 171, 4, 41)),
        ("rest", (0.41319, 0.00962, 34, 1, 173, 42)),
    ]:
        panel = [fp64["solo", mode, str(i)] for i in range(256)]
        ids = {r[k] for r in panel for k in ("a", "b")}
        require(len(ids) == 512 and not (ids & used), "held-out token overlap")
        diff = [r for r in panel if r["top_a"] != r["top_b"]]
        counts = [sum(r["top"] == r[k] for r in diff) for k in ("top_a", "top_b")]
        summary = (
            round(median(float(r["js_a"]) for r in panel), 5),
            round(median(float(r["js_b"]) for r in panel), 5),
            sum(r["top"] == r["top_a"] for r in panel),
            *counts,
            len(diff) - sum(counts),
        )
        require(summary == expected, f"{mode}: {summary}")
        require(
            sum(float(r["ratio"]) > 0.5 for r in panel) == 163, "geometric reversals"
        )
        require(
            round(median(float(r["ratio"]) for r in panel) * 100, 2) == 67.79,
            "distance share",
        )
        print(f"{mode:4}  JS to A/B, kept A, distinct-top pairs A/B/other  {summary}")
    print("FP32 vs FP64: 0 nearest-distribution changes, 1 top-1 change")


TARGET = ["C1", "C2", "C3", "K1", "K2", "K3"]
FAMILY = TARGET + ["O1", "O2"]
SHARED = ["A", "B", "full", "pc1", "rest", "flip", "rand", "donor"]


def table(run, name):
    with (FOLLOW / "data" / run / name).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def panel(run):
    """All 16,384 pair-frame rows of an exploration run, after rechecking what they rest on."""
    checks = table(run, "explore_checks.csv")
    seeds = {(c["family"], c["sample"]): int(c["seed"]) for c in checks}
    require(len(checks) == len(seeds) == 64, f"check panel: {run}")
    for c in checks:
        last = c["family"][0] == "K"  # the slot is the last position: full must equal B
        require(
            seeds[c["family"], c["sample"]]
            == 31000 + 100 * FAMILY.index(c["family"]) + int(c["sample"])
            and float(c["identity_max_abs"]) <= 1e-9
            and (c["full_max_abs"] != "") == last
            and (not last or float(c["full_max_abs"]) <= 1e-9)
            and c["valid"] == "1",
            f"condition 2: {run} {c['family']} {c['sample']}",
        )
    rows = table(run, "explore_frames.csv")
    keys = {(r["family"], r["sample"], r["pair"]) for r in rows}
    require(
        len(rows) == len(keys) == 64 * 256
        and {k[:2] for k in keys} == set(seeds)
        and all(r["valid"] == "1" for r in rows),
        f"pair-frame panel: {run}",
    )
    for r in rows:
        a, b, full = (float(r[k]) for k in ("lo_A", "lo_B", "lo_full"))
        r["sep"], r["mid"], r["s"] = a - b, (a + b) / 2, a - full
        r["ends"] = a >= 1 and b <= -1 and r["s"] >= 1
        r["diff"] = r["sep"] >= 2 and r["s"] >= 1
        stored = (r["eligible"], r["both_ends"], r["usable"])
        if r["family"] in TARGET:
            expected = (str(int(r["diff"])), str(int(r["ends"])), "")
        else:
            expected = ("", "", str(int(a >= 1)))
        require(stored == expected, f"stored eligibility: {run}")
    return rows


def share(rows, test):
    return round(sum(map(test, rows)) / len(rows), 3)


def rank_correlation(x, y):
    def ranks(values):
        order = sorted(range(len(values)), key=values.__getitem__)
        out, i = [0.0] * len(values), 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in order[i : j + 1]:
                out[k] = (i + j) / 2
            i = j + 1
        return out

    x, y = ranks(x), ranks(y)
    mx, my = sum(x) / len(x), sum(y) / len(y)
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return cov / (sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y)) ** 0.5


def gate(rows, rule):
    """Eligibility, mediation ratio and surviving families per task under one rule."""
    wide = (
        (lambda r: r["sep"] >= 2)
        if rule == "diff"
        else (lambda r: float(r["lo_A"]) >= 1 and float(r["lo_B"]) <= -1)
    )
    rates, ratios, valid = [], [], {"C": 0, "K": 0}
    for family in TARGET:
        group = [r for r in rows if r["family"] == family]
        mu = median(r["s"] / r["sep"] for r in group if wide(r))
        rates.append(share(group, lambda r: r[rule]))
        ratios.append(round(mu, 3))
        valid[family[0]] += 2 * sum(r[rule] for r in group) >= len(group) and (
            family[0] == "K" or mu >= 0.25
        )
    return rates, ratios[:3], valid


def exploration():
    """LRC-00-B: the run that stopped at the gate, the rule of protocol v0.4, and the rerun."""
    first, rerun = panel("explore_v03"), panel("explore_v04")
    for old, new in zip(first, rerun):
        require(
            all(old[k] == new[k] for k in ["family", "sample", "pair", "a", "b", "ratio_c"])
            and all(old["lo_" + run] == new["lo_" + run] for run in SHARED),
            "the rerun differs from the stopped run",
        )
    require(all(r["lo_D"] == "" for r in first), "donor log-odds in the first run")
    on = [r for r in rerun if r["family"] in TARGET]

    # Both rules on the same rows: rates, mediation ratio in C1 to C3, valid families per task.
    for rule, label, target in [
        (
            "ends",
            "both-ends rule ",
            (
                [0.565, 0.447, 0.468, 0.272, 0.363, 0.433],
                [0.928, 0.971, 0.94],
                {"C": 1, "K": 0},
            ),
        ),
        (
            "diff",
            "difference rule",
            (
                [0.887, 0.638, 0.707, 0.651, 0.749, 0.745],
                [0.905, 0.964, 0.916],
                {"C": 3, "K": 3},
            ),
        ),
    ]:
        got = gate(on, rule)
        require(got == target, f"LRC-00-B gate under the {label.strip()}: {got}")
        short = sum(
            2 * sum(r[rule] for r in frame) < len(frame)
            for frame in (
                [r for r in on if (r["family"], r["sample"]) == (family, str(sample))]
                for family in TARGET
                for sample in range(8)
            )
        )
        require(short == (27 if rule == "ends" else 10), f"frames below half: {short}")
        print(
            f"LRC-00-B exploration, {label}  eligible {min(got[0])} .. {max(got[0])}, "
            f"valid families C {got[2]['C']} K {got[2]['K']}, {short} of 48 frames below half"
        )
    seps = [
        round(median(r["sep"] for r in on if r["family"] == family), 2) for family in TARGET
    ]
    require(seps == [9.17, 6.99, 8.76, 3.72, 5.44, 6.76], f"separation: {seps}")
    centres = [
        median(r["mid"] for r in on if (r["family"], r["sample"]) == (family, str(sample)))
        for family in TARGET[3:]
        for sample in range(8)
    ]
    require(
        (round(min(centres), 1), round(max(centres), 1)) == (-5.9, 9.4),
        "frame centres in the recall families",
    )
    far = {r["pair"] for r in on if r["family"][0] == "C" and abs(r["mid"]) > 800}
    require(far == {"32", "64", "240"}, "pairs with an extreme centre")
    chosen = [r for r in on if r["diff"]]
    alike = sum((float(r["lo_A"]) > 0) == (float(r["lo_B"]) > 0) for r in chosen)
    require((alike, len(chosen)) == (2825, 8962), "eligible frames without a sign change")

    # Strata: frames, median e and band share for pc1 and rest, median S.
    expected = {
        "C1": ((1157, 0.011, 0.819, 0.991, 0.815, 14.11), (659, 0.035, 0.627, 0.974, 0.631, 3.17)),
        "C2": ((915, 0.041, 0.655, 0.971, 0.68, 13.95), (391, 0.114, 0.517, 0.877, 0.563, 6.26)),
        "C3": ((959, 0.06, 0.726, 0.933, 0.693, 16.95), (489, 0.088, 0.548, 0.885, 0.55, 4.84)),
        "K1": ((557, -0.001, 0.856, 0.995, 0.838, 8.92), (776, -0.0, 0.613, 0.997, 0.675, 4.71)),
        "K2": ((743, -0.0, 0.704, 0.997, 0.79, 11.45), (790, 0.001, 0.587, 1.001, 0.608, 5.3)),
        "K3": ((886, 0.004, 0.698, 0.999, 0.861, 13.29), (640, -0.02, 0.492, 0.991, 0.502, 5.14)),
    }
    centre = {  # rank correlation of mid with the donor run, median |mid - LO_D|
        "C1": (0.81, 0.991),
        "C2": (0.796, 0.825),
        "C3": (0.74, 1.065),
        "K1": (0.484, 2.061),
        "K2": (0.734, 1.965),
        "K3": (0.598, 2.19),
    }
    for family, target in expected.items():
        group = [r for r in on if r["family"] == family]
        got = []
        for ends in (True, False):
            part = [r for r in group if r["diff"] and r["ends"] == ends]
            pc1, rest = (
                [(float(r["lo_A"]) - float(r["lo_" + move])) / r["s"] for r in part]
                for move in ("pc1", "rest")
            )
            got.append(
                (
                    len(part),
                    round(median(pc1), 3),
                    round(sum(-0.2 <= e <= 0.2 for e in pc1) / len(part), 3),
                    round(median(rest), 3),
                    round(sum(0.8 <= e <= 1.2 for e in rest) / len(part), 3),
                    round(median(r["s"] for r in part), 2),
                )
            )
        require(tuple(got) == target, f"LRC-00-B strata {family}: {got}")
        require(got[1][2] < got[0][2] and got[1][4] < got[0][4], f"band shares {family}")
        donor = [float(r["lo_D"]) for r in group]
        mids = [r["mid"] for r in group]
        got = (
            round(rank_correlation(mids, donor), 3),
            round(median(abs(m - d) for m, d in zip(mids, donor)), 3),
        )
        require(got == centre[family], f"LRC-00-B centre {family}: {got}")
    for i, label in enumerate(["both ends      ", "difference only"]):
        cols = list(zip(*(t[i] for t in expected.values())))
        print(
            f"LRC-00-B rerun, {label}  pc1 median e {min(cols[1])} .. {max(cols[1])} "
            f"(in band {min(cols[2])} .. {max(cols[2])}), "
            f"rest {min(cols[3])} .. {max(cols[3])} "
            f"(in band {min(cols[4])} .. {max(cols[4])}), "
            f"median S {min(cols[5])} .. {max(cols[5])}"
        )
    cols = list(zip(*centre.values()))
    print(
        f"LRC-00-B rerun, centre vs donor run: rank correlation {min(cols[0])} .. {max(cols[0])}, "
        f"median |mid - LO_D| {min(cols[1])} .. {max(cols[1])}"
    )


def rehearsal(run, expected, pool):
    """A rehearsal of the solo stage and the analysis on the exploration pairs.

    Rechecks the solo table against the LRC-00 archive, repeats the analysis from the
    committed pair-frame and solo tables, and requires the stored transplant table byte for
    byte. pool names the reading of "valid family" that wrote the stored table: the code
    before protocol v0.7 ("judged") pooled the judged tasks only and had no big_move
    column. The figures are those of the current code in either case.
    """
    sys.path.insert(0, str(FOLLOW))
    import analyze
    import freeze

    rows = panel(run)
    for old, new in zip(panel("explore_v04"), rows):
        require(
            all(old[k] == new[k] for k in ["family", "sample", "pair", "a", "b", "ratio_c"])
            and all(old["lo_" + r] == new["lo_" + r] for r in SHARED + ["D"]),
            f"the context stage of {run} differs from the rerun",
        )
    for r in rows:
        r["pair"], r["sample"], r["valid"] = int(r["pair"]), int(r["sample"]), 1
        r["ratio_c"] = float(r["ratio_c"])
        for k in list(r):
            if k.startswith("lo_"):
                r[k] = float(r[k])
        r["eligible"], r["both_ends"] = int(r["diff"]), int(r["ends"])
        r["usable"] = int(r["lo_A"] >= 1)

    solo = {(int(r["precision"]), int(r["pair"]), r["mode"]): r for r in table(run, "explore_solo.csv")}
    require(len(solo) == 1024, "solo panel")
    # One row per forward pass and precision. The tolerance applies to FP64 only.
    swap = freeze.solo_checks(FOLLOW / "data" / run / "explore_solo_checks.csv", 256, "explore")
    require({k: f"{v:.1e}" for k, v in swap.items()} == expected["swap"], f"solo full swap: {swap}")
    # On the reference machine the two precisions give the same top token everywhere.
    require(
        all(solo[32, pair, mode][k] == r[k] for (p, pair, mode), r in solo.items() if p == 64 for k in ("top", "top_a", "top_b")),
        f"FP32 and FP64 top-1 in {run}",
    )
    worst = {}
    for precision, name, size in [(64, "double", 2048), (32, "swap", 9216)]:
        gap, tops, seen = 0.0, 0, 0
        for old in data(name, size):
            if old["condition"] == "solo" and float(old["t"]) == 1:
                new = solo[precision, int(old["pair"]), old["mode"]]
                require((new["a"], new["b"]) == (old["a"], old["b"]), "solo pairs")
                seen += 1
                tops += any(new[k] != old[k] for k in ("top", "top_a", "top_b"))
                gap = max(
                    [gap]
                    + [abs(float(new[k]) - float(old[k])) for k in ("js_a", "js_b", "js_ab", "ratio")]
                )
        require(seen == 512, "solo rows in the archive")
        worst[precision] = (tops, f"{gap:.1e}")
    require(worst == expected["archive"], f"solo stage against the archive: {worst}")

    # Every stored field of every transplant, blanks included.
    text = analyze.table([analyze.analyse(rows, solo, rule, pool=pool) for rule in analyze.RULES])
    if pool == "judged":
        lines = list(csv.reader(text.splitlines()))
        skip = lines[0].index("big_move")
        short = io.StringIO(newline="")
        csv.writer(short).writerows(line[:skip] + line[skip + 1 :] for line in lines)
        text = short.getvalue()
    stored = (FOLLOW / "data" / run / "explore_transplants.csv").read_bytes()
    require(text.encode() == stored and len(text.splitlines()) == 1 + 2 * 256 * 2, f"stored transplant table: {run}")

    for rule in analyze.RULES:
        result = analyze.analyse(rows, solo, rule)
        units = result["units"]
        got = {}
        for name in ("h1", "h2"):
            tags = [u[name][end] for u in units for end in analyze.ENDS]
            got[name] = (
                tags.count("case") + tags.count("candidate"),
                tags.count("case"),
                result["verdict"][name],
            )
        got["tasks"] = result["tasks"]
        require(got == expected[rule], f"{run} under {analyze.RULES[rule]}: {got}")
        if rule == "eligible":
            # The figures quoted in the run log of protocol.md.
            why = Counter(
                (u["component"], end, reason)
                for u in units
                for (end, _), (_, reason) in u["label"].items()
            )
            words = Counter((u["component"], end, *u["word"][end]) for u in units for end in "AB")
            donor = [
                round(median(v[f]["donor"] for v in result["values"].values() if f in v), 2)
                for f in TARGET
            ]
            quoted = dict(
                undecided=sum(u["function"][end][0] == "undecided" for u in units for end in "AB"),
                control=(why["rest", "A", analyze.REASONS[2]], why["rest", "B", analyze.REASONS[2]]),
                pc1_a=tuple(why["pc1", "A", analyze.REASONS[i]] for i in (0, 3, 2)),
                nonspecific=sum(u["nonspecific"] for u in units),
                donor=(min(donor), max(donor)),
                pc1_word=(words["pc1", "A", "same", True], *(sum(words["pc1", "A", k, n] for n in (True, False)) for k in ("different", "close call"))),
                rest_word=(words["rest", "B", "same", True], *(sum(words["rest", "B", k, n] for n in (True, False)) for k in ("different", "close call"))),
                rest_b_cases=sum(u["h1"]["B"] == "case" for u in units if u["component"] == "rest"),
            )
            require(quoted == expected["quoted"], f"{run}, figures in the run log: {quoted}")
        # The matched comparison of the word-differs and word-same transplants.
        compared = [
            (c["component"], c["end"], c["task"], c["treated"], c["controls"], c["matched"],
             *(round(c[k], 3) + 0.0 for k in ("median", "low", "high")), c["statement"])
            for c in analyze.compare(result, solo)
        ]
        require(compared == expected["compared"][rule], f"{run}, matched comparison: {compared}")
        # The units whose word differs from A, whatever the function: how many, small moves
        # (and how many of those with the function undecided), large moves, and those
        # without a valid family. Then the pairs in which each family is valid, and the
        # median family value of C1 for pc1, rest and donor.
        moves = Counter(
            (u["component"], u["big"], u["function"]["A"][0] == "undecided")
            for u in units
            if u["word"]["A"][0] == "different"
        )
        count = lambda c, big: moves[c, big, False] + moves[c, big, True]
        valid = Counter(f for v in result["values"].values() for f in v)
        first = [v["C1"] for v in result["values"].values() if "C1" in v]
        seen = dict(
            moves={
                c: (count(c, False) + count(c, True) + count(c, None), count(c, False), moves[c, False, True], count(c, True), count(c, None))
                for c in analyze.CONTROL
            },
            valid=[valid[f] for f in TARGET],
            c1=tuple(round(median(v[m] for v in first), 3) for m in ("pc1", "rest", "donor")),
        )
        require(seen == expected["reach"][rule], f"{run} under {analyze.RULES[rule]}: {seen}")
        if pool == "surviving":
            print(
                f"LRC-00-B rehearsal {run} (exploration pairs, not a result), {analyze.RULES[rule]}: "
                f"tasks {got['tasks']}, hypothesis 1 candidates {got['h1'][0]} cases {got['h1'][1]}, "
                f"hypothesis 2 candidates {got['h2'][0]} cases {got['h2'][1]}"
            )


def correction(before, after):
    """What the valid-family correction of protocol v0.7 changed between two rehearsals.

    The two runs measured the same tables. The stored transplant tables differ in rows of
    the both-ends rule only, and in no judgement.
    """
    old, new = (table(run, "explore_transplants.csv") for run in (before, after))
    key = lambda r: (r["rule"], r["pair"], r["component"])
    require([key(r) for r in old] == [key(r) for r in new], "transplant rows of the two rehearsals")
    judged = [k for k in old[0] if k.split("_")[0] in ("function", "note", "word", "near", "h1", "h2", "label")]
    require(len(judged) == 2 * 6 + 4, "judgement columns")
    changed = [x for x, y in zip(old, new) if any(x[k] != y[k] for k in x)]
    require(
        len(changed) == 260
        and {x["rule"] for x in changed} == {"both_ends"}
        and all(x[k] == y[k] for x, y in zip(old, new) for k in judged),
        f"reach of the valid-family correction: {len(changed)} rows",
    )
    print(
        f"LRC-00-B, {before} against {after}: {len(changed)} of {len(new)} stored rows differ, "
        "all under the both-ends rule, none in a judgement"
    )


def confirmation_ids():
    """The committed confirmation pairs: 512 pairs of new vocabulary IDs (run: data/confirm)."""
    with (FOLLOW / "confirm_ids.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = [int(r[k]) for r in rows for k in ("a", "b")]
    used = {int(r[k]) for r in data("double", 2048) for k in ("a", "b")}
    for name, size in [("143000_paired", 5696), ("pc_test", 3072), ("prefix", 1752)]:
        used |= {int(r["token"]) for r in data(name, size) if r["token"]}
    require(
        [int(r["pair"]) for r in rows] == list(range(512))
        and len(set(ids)) == 1024
        and all(2 <= i <= 50276 for i in ids)
        and len(used) == 672
        and not used & set(ids),
        "confirmation pairs",
    )
    print("LRC-00-B confirmation pairs: 512 pairs, 1024 IDs, none used by LRC-00")


def acceptance(run):
    """The reference machine against the archived FP64 endpoints, by input condition."""
    fresh = table(run, "double.csv")
    archive = data("double", 2048)
    require(len(fresh) == 2048, "fresh endpoint panel")
    worst = {"solo": 0.0, "bos": 0.0}
    for new, old in zip(fresh, archive):
        key = ["condition", "mode", "pair", "t", "a", "b"]
        require([new[k] for k in key] == [old[k] for k in key], "endpoint keys and pairs")
        if float(old["t"]) == 1:
            require(
                all(new[k] == old[k] for k in ["top", "top_a", "top_b"])
                and float(new["js_a"]) != float(new["js_b"])
                and (float(new["js_a"]) < float(new["js_b"]))
                == (float(old["js_a"]) < float(old["js_b"])),
                "endpoint decisions on the reference machine",
            )
        worst[old["condition"]] = max(
            [worst[old["condition"]]]
            + [abs(float(new[k]) - float(old[k])) for k in ("js_a", "js_b")]
        )
    got = {k: f"{v:.1e}" for k, v in worst.items()}
    require(got == {"solo": "3.2e-08", "bos": "3.4e-05"}, f"JS against the archive: {got}")
    stored = (FOLLOW / "data" / run / "accept.txt").read_text().splitlines()
    require(stored[-1] == "ACCEPT yes", f"acceptance output of {run}")
    return got


def confirmation(expected):
    """The confirmation run (protocol step 5). Attempt 2 is the published one.

    Rechecks the attempt history and records, the frame checks, the pair-frame table and the
    solo table against the registered design and the committed pair list. With the analysis
    code that attempt 2 recorded, it repeats the analysis from the committed tables and
    requires the report, the pair-frame table and the transplant table byte for byte. The
    context table (60 MB) is not committed; its SHA-256 is listed. A change to a table that
    reaches no output cannot show in the regenerated ones: the listed digests and
    evidence.sha256 pin the tables. Attempt 1 stopped in the input check of the analysis:
    its measurement tables have the digests of attempt 2's, and its metadata differs in the
    commit and the time only. The figures quoted in protocol.md and README.md are checked
    last.
    """
    sys.path.insert(0, str(FOLLOW))
    import analyze
    import freeze
    import gate

    base = FOLLOW / "data" / "confirm"
    run, here = "confirm/attempt-2", base / "attempt-2"
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()

    # One attempt stopped before any judgement; the next one reached the analysis, once.
    history = [line.split("\t") for line in (base / "attempts.txt").read_text().splitlines()]
    steps = ["the judgement checks", "the archived endpoints", "acceptance", "the solo stage", "the context stage", "the analysis"]
    events = lambda n, analysed: [
        (f"attempt {n}", event)
        for event in ["started"] + ["stage " + s for s in steps] + ["analysis started"] * analysed + ["ended"]
    ]
    require([tuple(f[1:3]) for f in history] == events(1, 0) + events(2, 1), "confirmation history")
    started = {f[1]: f[3:] for f in history if f[2] == "started"}
    ended = {f[1]: f[3:] for f in history if f[2] == "ended"}
    first, second = expected["commits"]
    require(
        ended == {"attempt 1": ["status 1 during the analysis"], "attempt 2": ["status 0 during the analysis"]}
        and started["attempt 1"][::2] == [f"commit {first}", "reason: first start"]
        and started["attempt 2"][0] == f"commit {second}"
        and started["attempt 2"][2].startswith("reason: attempt 1 stopped in the input check of the analysis"),
        "confirmation attempts",
    )
    records = []
    for n, commit in enumerate(expected["commits"], 1):
        lines = (base / f"attempt-{n}" / "attempt.txt").read_text().splitlines()
        require(
            lines[:4] == [f"attempt {n}", f"commit {commit}", f"directory <clone>/runs/lrc00b.confirm/attempt-{n}", "registry <clone>/.git/lrc00b.confirm"]
            and all(line.split()[0] == "sha256" for line in lines[4:]),
            f"record of attempt {n}",
        )
        records.append({f[2]: f[1] for f in map(str.split, lines[4:])})
    # The two attempts fetched the same files but the analysis code and its checks (v0.9).
    require(
        records[0].keys() == records[1].keys()
        and {name for name in records[0] if records[0][name] != records[1][name]} == {"analyze.py", "selftest.py"},
        "files of the two attempts",
    )
    record = records[1]
    # The analysis code of this checkout is the code attempt 2 ran: the regenerations below
    # repeat that analysis.
    require(
        all(digest(FOLLOW / name) == record[name] for name in ("analyze.py", "freeze.py", "gate.py")),
        "analysis code of attempt 2",
    )
    # The analysis ran the code recorded for its attempt, in the registered environment.
    mark = (here / "analysis.started").read_text().splitlines()
    require(
        mark[0] == "analysis started"
        and sorted(f[0] for f in map(str.split, mark[1:])) == ["analyze.py", "freeze.py", "gate.py"]
        and all(record[name] == value for name, value in map(str.split, mark[1:])),
        "analysis mark of attempt 2",
    )
    require(
        digest(here / "environment.txt") == record["registered_environment.txt"]
        and (here / "selftest.txt").read_text() == "LRC-00-B judgement checks passed\n"
        and (base / "attempt-1" / "accept.txt").read_bytes() == (here / "accept.txt").read_bytes()
        and (base / "attempt-1" / "analysis.txt.err").read_text() == "a solo value is outside its range: pair 87\n",
        "environment, judgement checks and acceptance of the attempts",
    )

    # The two attempts measured the same tables.
    def listed(n):
        lines = (base / f"attempt-{n}" / "tables.sha256").read_text().splitlines()
        return {name.removeprefix("data/"): value for value, name in (line.split("  ", 1) for line in lines)}

    old, new = listed(1), listed(2)
    measured = ["confirm_checks.csv", "confirm_context.csv", "confirm_solo.csv", "confirm_solo_checks.csv", "double.csv"]
    metadata = ["confirm_meta.json", "confirm_solo_meta.json"]
    require(
        sorted(old) == sorted(measured + metadata)
        and sorted(new) == sorted(measured + metadata + ["confirm_frames.csv", "confirm_transplants.csv"])
        and all(old[name] == new[name] for name in measured)
        and new["confirm_context.csv"] == expected["context"]
        and all(digest(here / name) == value for name, value in new.items() if name != "confirm_context.csv"),
        "tables of the two attempts",
    )
    for name in metadata:
        before, after = base / "attempt-1" / name, here / name
        require(digest(before) == old[name], f"metadata of attempt 1: {name}")
        a, b = json.loads(before.read_text()), json.loads(after.read_text())
        require(a.keys() == b.keys() and {k for k in a if a[k] != b[k]} == {"commit", "seconds"}, f"metadata of the attempts: {name}")

    # The frames, from their check values, and the pair-frame table.
    pairs = {k: (str(a), str(b)) for k, (a, b) in enumerate(freeze.manifest(FOLLOW / "confirm_ids.csv"))}
    valid = {}
    for c in table(run, "confirm_checks.csv"):
        family, sample = c["family"], int(c["sample"])
        exact = family[0] == "K"
        ok = float(c["identity_max_abs"]) <= freeze.TOLERANCE and (not exact or float(c["full_max_abs"]) <= freeze.TOLERANCE)
        require(
            c["stage"] == "confirm"
            and int(c["seed"]) == freeze.FRAME_SEED["confirm"] + 100 * gate.FAMILIES.index(family) + sample
            and (c["full_max_abs"] != "") == exact
            and c["valid"] == str(int(ok))
            and (family, sample) not in valid,
            f"confirmation frame check: {family} {sample}",
        )
        valid[family, sample] = ok
    require(len(valid) == 64 and sum(valid.values()) == expected["valid frames"], "confirmation frames")
    rows = []
    for r in table(run, "confirm_frames.csv"):
        family, sample, pair = r["family"], int(r["sample"]), int(r["pair"])
        ok = valid[family, sample]
        require(r["stage"] == "confirm" and pairs[pair] == (r["a"], r["b"]) and r["valid"] == str(int(ok)), f"pair-frame {family} {sample} {pair}")
        row = dict(stage="confirm", family=family, sample=sample, pair=pair, a=r["a"], b=r["b"], valid=int(ok),
                   ratio_c=float(r["ratio_c"]) if ok else None)
        for name in gate.RUNS:
            row["lo_" + name] = float(r["lo_" + name]) if ok else None
            require(ok or r["lo_" + name] == "", f"a value of an invalid frame: {family} {sample} {pair}")
        if ok:  # as gate.frames derives them
            A, B = row["lo_A"], row["lo_B"]
            row.update(sep=A - B, mid=(A + B) / 2, s=A - row["lo_full"])
            if family in gate.OFF:
                row["usable"] = int(A >= 1)
            else:
                row.update(eligible=int(row["sep"] >= 2 and row["s"] >= 1), both_ends=int(A >= 1 and B <= -1 and row["s"] >= 1))
        require(
            all(r[k] == ("" if row.get(k) is None else str(row[k])) for k in ["ratio_c", "sep", "mid", "s", "eligible", "both_ends", "usable"]),
            f"stored values of pair-frame {family} {sample} {pair}",
        )
        rows.append(row)
    keys = [(gate.FAMILIES.index(r["family"]), r["sample"], r["pair"]) for r in rows]
    require(keys == sorted(set(keys)) and len(keys) == 64 * 512, "pair-frame panel of the confirmation")

    # The solo table passes the input checks of the analysis.
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        Path("data").symlink_to(here.resolve())
        solo = analyze.solo_table("confirm", pairs)
        swap = freeze.solo_checks("data/confirm_solo_checks.csv", 512, "confirm")
    require({k: f"{v:.1e}" for k, v in swap.items()} == expected["swap"], f"solo full swap of the confirmation: {swap}")
    require(
        all(solo[32, pair, mode][k] == r[k] for (p, pair, mode), r in solo.items() if p == 64 for k in ("top", "top_a", "top_b")),
        "FP32 and FP64 top-1 in the confirmation",
    )
    # What stopped attempt 1 (protocol.md, v0.9): in the solo table that both attempts
    # measured, FP32 values of JS above ln 2 by more than the 1e-6 that attempt 1 allowed.
    # The pairs above that by precision, and the largest excess over ln 2 by precision.
    js = [(p, pair, float(r[k]) - math.log(2)) for (p, pair, _), r in solo.items() for k in ("js_a", "js_b", "js_ab")]
    over = {p: sorted({pair for q, pair, x in js if q == p and x > 1e-6}) for p in (32, 64)}
    largest = {p: f"{max(x for q, _, x in js if q == p):.1e}" for p in (32, 64)}
    require((over, largest) == expected["over ln 2"], f"JS above ln 2 in the solo table: {over} {largest}")

    # Every stored field of every transplant, then the figures of the report.
    results = [analyze.analyse(rows, solo, rule) for rule in analyze.RULES]
    text = analyze.table(results)
    stored = (here / "confirm_transplants.csv").read_bytes()
    require(text.encode() == stored and len(text.splitlines()) == 1 + 2 * 512 * 2, "stored transplant table of the confirmation")
    # The whole analysis again, by analyze.main itself on copies of the committed tables. What
    # needs the attempt or the context table, which is not committed, is replaced by what was
    # checked above: the pair-frame rows, the pairs and the output directory. The report, the
    # pair-frame table and the transplant table must come out byte for byte.
    printed = io.StringIO()
    saved = gate.frames, analyze.registered, analyze.begin, sys.argv
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        Path("data").mkdir()
        for name in ("confirm_meta.json", "confirm_solo_meta.json", "confirm_checks.csv", "confirm_solo.csv", "confirm_solo_checks.csv"):
            (Path("data") / name).write_bytes((here / name).read_bytes())
        gate.frames = lambda stage, meta: [dict(r) for r in rows]
        analyze.registered = lambda stage, meta, solo_meta, rows: pairs
        analyze.begin = lambda stage: (Path("data"), [])
        sys.argv = ["analyze.py", "confirm"]
        try:
            with contextlib.redirect_stdout(printed):
                analyze.main()
        finally:
            gate.frames, analyze.registered, analyze.begin, sys.argv = saved
        require(
            printed.getvalue().encode() == (here / "analysis.txt").read_bytes()
            and (Path("data") / "confirm_frames.csv").read_bytes() == (here / "confirm_frames.csv").read_bytes()
            and (Path("data") / "confirm_transplants.csv").read_bytes() == stored,
            "the confirmation analysis, regenerated by analyze.main",
        )
    print(
        f"LRC-00-B confirmation (attempt 2, {second[:7]}): analysis.txt, the pair-frame table and "
        "the transplant table regenerated byte for byte with the recorded analysis code"
    )
    report = (here / "analysis.txt").read_text().splitlines()
    require(
        report[1] == f"commit {second}  dirty files 0  torch 2.12.1+cpu  python 3.12.14  threads 16"
        and report[6].startswith(f"frames 64  invalid {64 - expected['valid frames']}  "),
        "header of the confirmation report",
    )
    # The reading of "valid family" before v0.7 changes no judgement here: it can only
    # matter when one task is judged (protocol.md, the function section).
    for rule, result in zip(analyze.RULES, results):
        earlier = analyze.analyse(rows, solo, rule, pool="judged")
        require(
            earlier["verdict"] == result["verdict"]
            and [[u[k] for k in ("function", "h1", "h2")] for u in earlier["units"]]
            == [[u[k] for k in ("function", "h1", "h2")] for u in result["units"]],
            f"the two readings of a valid family under {analyze.RULES[rule]}",
        )
    for rule, result in zip(analyze.RULES, results):
        units = result["units"]
        got = {"tasks": result["tasks"]}
        got["undecided"] = dict(
            Counter((u["component"], end) for u in units for end in analyze.ENDS if u["function"][end][0] == "undecided")
        )
        for name in ("h1", "h2"):
            tags = Counter((u["component"], end, u[name][end]) for u in units for end in analyze.ENDS)
            count = lambda keep: sum(v for (_, _, tag), v in tags.items() if tag in keep)
            got[name] = (count({"case", "candidate"}), count({"case"}), result["verdict"][name])
            got[name + " by end"] = {
                (c, end): (tags[c, end, "case"] + tags[c, end, "candidate"], tags[c, end, "case"])
                for c in analyze.CONTROL
                for end in analyze.ENDS
            }
            line = f"{analyze.RULES[rule]:15}  hypothesis {name[1]}: {result['verdict'][name]}"
            require(line in report, f"conclusion in the report: {line}")
        moves = Counter(
            (u["component"], u["big"], u["function"]["A"][0] == "undecided")
            for u in units
            if u["word"]["A"][0] == "different"
        )
        both = lambda c, big: moves[c, big, False] + moves[c, big, True]
        got["moves"] = {
            c: (both(c, False) + both(c, True) + both(c, None), both(c, False), moves[c, False, True], both(c, True), both(c, None))
            for c in analyze.CONTROL
        }
        families = Counter(f for v in result["values"].values() for f in v)
        got["valid"] = [families[f] for f in TARGET]
        got["compared"] = [
            (c["component"], c["end"], c["task"], c["treated"], c["controls"], c["matched"],
             *(round(c[k], 3) + 0.0 for k in ("median", "low", "high")), c["statement"])
            for c in analyze.compare(result, solo)
        ]
        require(got == expected[rule], f"confirmation under {analyze.RULES[rule]}: {got}")
        print(
            f"LRC-00-B confirmation (attempt 2, {second[:7]}), {analyze.RULES[rule]}: tasks {got['tasks']}, "
            f"hypothesis 1 candidates {got['h1'][0]} cases {got['h1'][1]} ({got['h1'][2]}), "
            f"hypothesis 2 candidates {got['h2'][0]} cases {got['h2'][1]} ({got['h2'][2]})"
        )
        if rule != "eligible":
            continue
        # The other figures quoted in the record of protocol.md and in the report (README.md).
        forward = {(u["pair"], u["component"]) for u in units if u["h2"]["A"] == u["h1"]["B"] == "case"}
        back = {(u["pair"], u["component"]) for u in units if u["h1"]["A"] == u["h2"]["B"] == "case"}
        on = [r for r in rows if r["valid"] and r["family"] in TARGET]
        chosen = [r for r in on if r["eligible"]]
        ends = {f: sum(r["both_ends"] for r in on if r["family"] == f) for f in TARGET}
        far = [r for r in on if abs(r["mid"]) > 100]
        wide = Counter((r["family"], r["sample"]) for r in far)

        # Ranges over the families, read from the tables of the report (the difference rule
        # comes first). The report itself was regenerated above.
        def under(title, size, header=True):
            at = report.index(title) + 1 + header
            return [line.split() for line in report[at : at + size]]

        def span(values):
            values = [float(v) for v in values]
            return (min(values), max(values))

        vectors = under("effect vectors: family values over the pairs where the family is valid", 12)
        strata = under("normalised effect e by stratum (descriptive; one unit is a pair-frame)", 90)
        centre = under("centre of the two responses and the cue-free D run (descriptive)", 6)
        rand = under("pc1 against rand, family value of pc1 minus that of rand (descriptive)", 6, header=False)
        gated = [f for f in under("[1] response separation, [3] mediation: difference rule (sep >= 2, S >= 1)", 8) if f[0] in TARGET]
        layer = lambda move, stratum, column: span(f[column] for f in strata if f[1:3] == [move, stratum])
        quoted = dict(
            times=[f[0][11:16] for f in history if f[2] in ("started", "analysis started", "ended")],
            intervals={
                (name, c, end): "{:.3f}..{:.3f}".format(*analyze.clopper_pearson(k, n))
                for name in ("h1", "h2")
                for (c, end), (n, k) in got[name + " by end"].items()
                if n
            },
            both=(len(forward), len(back), len(forward | back)),
            specific=result["specific"],
            same_side=(sum((r["lo_A"] > 0) == (r["lo_B"] > 0) for r in chosen), len(chosen)),
            half_both_ends=[(f, ends[f]) for f in TARGET if 2 * ends[f] >= 4096],
            wide_c=sorted({r["pair"] for r in on if r["family"][0] == "C" and abs(r["mid"]) > 100}),
            wide_k=sorted(wide[f, s] for f, s in wide if f[0] == "K"),
            wide_k_frames=sorted({(f, s) for f, s in wide if f[0] == "K"}),
            k3_frame_2=round(median(abs(r["mid"]) for r in on if (r["family"], r["sample"]) == ("K3", 2))),
            # The report: pair-frames with |mid| above 100 nats, the C frames of each such pair,
            # how many of them are eligible, and those of frame 2 of K3.
            far=(len(far), len(on)),
            far_c=dict(Counter(r["pair"] for r in far if r["family"][0] == "C")),
            far_eligible=(sum(r["eligible"] for r in far), sum(r["eligible"] for r in far if (r["family"], r["sample"]) == ("K3", 2))),
            ranges={
                "pc1 e": span(f[3] for f in vectors if f[0] == "pc1"),
                "rest e": span(f[3] for f in vectors if f[0] == "rest"),
                "donor e": span(f[4] for f in vectors if f[0] == "rest"),
                "pc1 - rand": span(f[4] for f in rand),
                "mu": span(f[11] for f in gated if f[0][0] == "C"),
                "ratio_c": span(f[12] for f in gated),
                "rank corr": span(f[7] for f in centre),
                "|mid - LO_D|": span(f[6] for f in centre),
                **{
                    (move, stratum): (layer(move, stratum, 4), layer(move, stratum, band))
                    for move, band in (("pc1", 5), ("rest", 6))
                    for stratum in ("both-ends", "diff-only")
                },
            },
        )
        require(quoted == expected["quoted"], f"figures in the confirmation record: {quoted}")


if __name__ == "__main__":
    check_archive()
    exchange(geometry())
    check_archive(FOLLOW, 73)
    exploration()
    # Every run that kept its endpoint table reproduces the archived decisions.
    runs = ("explore_v04", "explore_v06", "explore_v07", "explore_v08")
    print(f"LRC-00-B reference machine vs archive, {len(runs)} runs: largest JS difference {acceptance(runs[0])}")
    require(all(acceptance(run) == acceptance(runs[0]) for run in runs[1:]), "acceptance of the rehearsals")
    withheld = "withheld: no task keeps two families (conditions 1 to 3)"
    inside = "interval inside +-0.15"
    figures = {
        "archive": {64: (0, "3.2e-08"), 32: (1, "7.6e-05")},
        "swap": {32: "0.0e+00", 64: "4.7e-14"},
        "eligible": {
            "tasks": ["C", "K"],
            "h1": (361, 14, "observed"),
            "h2": (130, 3, "not observed; 95% upper bound on the proportion 0.066"),
        },
        "both_ends": {"tasks": [], "h1": (0, 0, withheld), "h2": (0, 0, withheld)},
        "quoted": dict(
            undecided=388,
            control=(137, 107),
            pc1_a=(56, 52, 48),
            nonspecific=0,
            donor=(0.47, 0.58),
            pc1_word=(186, 30, 15),
            rest_word=(177, 40, 10),
            rest_b_cases=14,
        ),
        # component, endpoint, task, treated, controls, matched, median, 5%, 95%, statement
        "compared": {
            "eligible": [
                ("pc1", "A", "C", 30, 205, 26, 0.002, -0.054, 0.069, inside),
                ("pc1", "A", "K", 26, 168, 22, 0.012, -0.018, 0.106, inside),
                ("pc1", "B", "C", 205, 43, 42, 0.051, 0.015, 0.089, inside),
                ("pc1", "B", "K", 176, 30, 29, -0.004, -0.073, 0.013, inside),
                ("rest", "A", "C", 212, 33, 33, 0.014, -0.026, 0.089, inside),
                ("rest", "A", "K", 182, 22, 22, 0.0, -0.03, 0.037, inside),
                ("rest", "B", "C", 38, 201, 37, 0.027, -0.011, 0.063, inside),
                ("rest", "B", "K", 36, 165, 34, -0.02, -0.056, 0.017, inside),
            ],
            "both_ends": [],  # no task is judged under the both-ends rule
        },
    }
    # Units whose word differs from A: all, small moves, small moves with the function
    # undecided, large moves, no valid family. Pairs in which each family is valid. The
    # median family value of C1 for pc1, rest and donor.
    figures["reach"] = {
        "eligible": dict(
            moves={"pc1": (30, 23, 15, 7, 0), "rest": (218, 62, 21, 156, 0)},
            valid=[251, 238, 253, 173, 212, 204],
            c1=(0.018, 0.982, 0.49),
        ),
        "both_ends": dict(
            moves={"pc1": (30, 16, 16, 1, 13), "rest": (218, 5, 5, 109, 104)},
            valid=[130, 0, 0, 0, 0, 0],
            c1=(0.016, 0.995, 0.493),
        ),
    }
    # explore_v06 was written before the corrections of protocol v0.7: its judgements stand.
    # explore_v07 repeats the run with the corrected code, on tables that did not change.
    for name in ("accept.txt", "double.csv", "environment.txt", "explore_checks.csv", "explore_frames.csv", "explore_solo.csv", "explore_solo_checks.csv"):
        require(
            (FOLLOW / "data/explore_v06" / name).read_bytes() == (FOLLOW / "data/explore_v07" / name).read_bytes(),
            f"runs 3 and 4 differ: {name}",
        )
    # explore_v08 repeats it with the code of protocol v0.8. Only the reports differ.
    for name in ("accept.txt", "double.csv", "environment.txt", "explore_checks.csv", "explore_frames.csv", "explore_solo.csv", "explore_solo_checks.csv", "explore_transplants.csv"):
        require(
            (FOLLOW / "data/explore_v07" / name).read_bytes() == (FOLLOW / "data/explore_v08" / name).read_bytes(),
            f"runs 4 and 5 differ: {name}",
        )
    rehearsal("explore_v06", figures, pool="judged")
    rehearsal("explore_v07", figures, pool="surviving")
    rehearsal("explore_v08", figures, pool="surviving")
    correction("explore_v06", "explore_v07")
    confirmation_ids()
    # The confirmation run: the figures of data/confirm/attempt-2/analysis.txt. Candidates
    # include the cases; "by end" gives them per component and endpoint.
    none = {(c, end): (0, 0) for c in ("pc1", "rest") for end in "AB"}
    require(acceptance("confirm/attempt-2") == acceptance(runs[0]), "acceptance of the confirmation")
    confirmation(
        {
            "commits": ("156e1c2762bdad6f741dd0420215e0be7e7d4a98", "880f2a35a402e5d3bc1070305f1c58b5d5055847"),
            "context": "6a95dca88ee10e9af8b1dfca3c6c45b57559d70c9e812dc9a86bfbab245b920c",
            "valid frames": 64,
            "swap": {32: "0.0e+00", 64: "4.1e-14"},
            # Pairs with a JS above ln 2 + 1e-6, and the largest excess over ln 2, by precision.
            "over ln 2": ({32: [87, 461], 64: []}, {32: "2.4e-06", 64: "1.2e-15"}),
            "eligible": {
                "tasks": ["C", "K"],
                # Units whose function is undecided, by component and endpoint.
                "undecided": {("pc1", "A"): 365, ("pc1", "B"): 18, ("rest", "A"): 152, ("rest", "B"): 424},
                "h1": (637, 22, "observed"),
                "h1 by end": {("pc1", "A"): (5, 5), ("pc1", "B"): (416, 0), ("rest", "A"): (197, 0), ("rest", "B"): (19, 17)},
                "h2": (149, 10, "observed"),
                "h2 by end": {("pc1", "A"): (93, 1), ("pc1", "B"): (0, 0), ("rest", "A"): (0, 0), ("rest", "B"): (56, 9)},
                "moves": {"pc1": (73, 47, 26, 26, 0), "rest": (421, 163, 69, 258, 0)},
                "valid": [436, 504, 493, 335, 299, 413],
                "compared": [
                    ("pc1", "A", "C", 71, 401, 64, -0.009, -0.042, 0.029, inside),
                    ("pc1", "A", "K", 60, 283, 53, 0.017, -0.011, 0.061, inside),
                    ("pc1", "B", "C", 416, 69, 68, 0.015, -0.018, 0.029, inside),
                    ("pc1", "B", "K", 310, 44, 44, 0.0, -0.019, 0.027, inside),
                    ("rest", "A", "C", 409, 70, 69, -0.001, -0.027, 0.032, inside),
                    ("rest", "A", "K", 306, 46, 46, 0.003, -0.032, 0.034, inside),
                    ("rest", "B", "C", 80, 391, 73, 0.0, -0.028, 0.03, inside),
                    ("rest", "B", "K", 64, 283, 57, 0.007, -0.022, 0.024, inside),
                ],
            },
            "both_ends": {
                "tasks": [],
                "undecided": {key: 512 for key in none},
                "h1": (0, 0, withheld),
                "h1 by end": none,
                "h2": (0, 0, withheld),
                "h2 by end": none,
                "moves": {"pc1": (73, 34, 34, 3, 36), "rest": (421, 28, 28, 178, 215)},
                "valid": [0, 245, 0, 0, 0, 0],
                "compared": [],
            },
            "quoted": dict(
                times=["16:59", "17:16", "17:36", "17:53", "17:53"],
                intervals={
                    ("h1", "pc1", "A"): "0.478..1.000",
                    ("h1", "pc1", "B"): "0.000..0.009",
                    ("h1", "rest", "A"): "0.000..0.019",
                    ("h1", "rest", "B"): "0.669..0.987",
                    ("h2", "pc1", "A"): "0.000..0.058",
                    ("h2", "rest", "B"): "0.076..0.283",
                },
                both=(0, 0, 0),
                specific={"pc1": (0, 2), "rest": (0, 360)},
                same_side=(6478, 18041),
                half_both_ends=[("C2", 2176)],
                wide_c=[50, 278, 337],
                wide_k=[512],
                wide_k_frames=[("K3", 2)],
                k3_frame_2=676,
                far=(582, 24576),
                far_c={50: 24, 278: 23, 337: 23},
                far_eligible=(407, 366),
                # min, max over the families; strata: the median e, then the share in its band
                ranges={
                    "pc1 e": (0.001, 0.081),
                    "rest e": (0.928, 1.001),
                    "donor e": (0.431, 0.649),
                    "pc1 - rand": (-0.13, -0.01),
                    "mu": (0.87, 0.945),
                    "ratio_c": (0.15, 0.771),
                    "rank corr": (0.471, 0.867),
                    "|mid - LO_D|": (0.722, 2.468),
                    ("pc1", "both-ends"): ((0.0, 0.063), (0.534, 0.76)),
                    ("pc1", "diff-only"): ((-0.002, 0.103), (0.452, 0.571)),
                    ("rest", "both-ends"): ((0.95, 1.005), (0.583, 0.808)),
                    ("rest", "diff-only"): ((0.9, 1.004), (0.5, 0.584)),
                },
            ),
        }
    )
