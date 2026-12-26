"""Reconstruct scores from demonstrated IDs and report the supplementary checks."""

import argparse
import csv
import gzip
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import layout04 as l
from layout04 import require

TASK = ("a", "b")
NEUTRAL = tuple(f"d{i}" for i in range(8))
PAIRS = (TASK, *zip(NEUTRAL[:4], NEUTRAL[4:], strict=True))


def load_columns(folder, key):
    with (folder / (key + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(folder, key, rows):
    with (folder / (key + ".csv")).open("x", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def near(x, y):
    return math.isclose(x, float(y), rel_tol=1e-10, abs_tol=1e-11)


def intervals(v, draws):
    require(len(v) == 22, "one independent layout per draw index")
    resamples = sorted(sum(map(v.__getitem__, d)) / 22 for d in draws)
    return dict(estimate=mean(v), low=resamples[499], high=resamples[19499])


def physical(ident, pair, seqs, frame):
    """For each query, find the actual answer repeated at the indicated end."""
    k, f, d, q, u, v = ident
    keys = frame["keys"]
    terms = frame["partial" if f == "byte" else "labels"]
    per_sequence = {}
    for i, seq in enumerate(seqs):
        token = seq[80 + v]
        query = (TASK + NEUTRAL)[keys.index(token)]
        require(len(seq) == 82 + v + q and seq[-1] in terms, "query position")
        end = "pq"[terms.index(seq[-1])]
        demo = seq[:80]
        matches = defaultdict(list)
        for start in range(u, 80, 10):
            key, marker, ans = demo[start], demo[start + 1 + d], demo[start + 2 + d]
            require(
                key in keys[:2] and marker in terms and ans in pair,
                "unexpected demo ID",
            )
            matches[key, marker].append(ans)
        require(
            len(matches) == 4
            and all(len(z) == 2 and z[0] == z[1] for z in matches.values()),
            "repetitions",
        )
        code = int(matches[keys[0], terms[0]][0] == pair[1])
        first = keys.index(demo[u])
        coord = (end, 1 - 2 * code, 1 - 2 * first, query)
        require(coord not in per_sequence, "duplicate coordinate")
        for a in range(2):
            for b in range(2):
                require(
                    matches[keys[a], terms[b]][0] == pair[code ^ a ^ b],
                    "counterassignment",
                )
        per_sequence[coord] = (
            i,
            matches[keys[0], seq[-1]][0],
            matches[token, seq[-1]][0] if query in TASK else None,
        )
    return per_sequence


def components(coord, pair, odds):
    """Average of eight X-correct minus Y-correct contrasts, then control pairs."""
    scores = []
    for a, b in PAIRS:
        vals = []
        for (t, m, o, query), (i, z, _) in coord.items():
            if query == a:
                j = coord[t, m, o, b][0]
                left, right = (i, j) if z == pair[0] else (j, i)
                vals.append((odds[left] - odds[right]) / 2)
        require(len(vals) == 8, "contrasts per pair")
        scores.append(math.fsum(vals) / 8)
    return scores[0], math.fsum(scores[1:]) / 4


def base_of(mode):
    return {"soft2": "soft", "soft7": "soft", "shift2": "shift", "shift7": "shift"}.get(
        mode, "clean" if mode not in ("soft", "shift") else mode
    )


def changes(rows, which, other, counter):
    for row in rows:
        a, b = float(row[which + "_lo"]), float(row[other + "_lo"])
        counter["n"] += 1
        counter["max_abs_lo"] = max(counter["max_abs_lo"], abs(a - b))
        counter["top"] += int(row[which + "_top"] != row[other + "_top"])
        counter["choice"] += int((a > 0, a < 0) != (b > 0, b < 0))


def behavior(rows, coord, pair, mode, result):
    origin = base_of(mode)
    lists = defaultdict(list)
    for (t, m, o, name), (i, _, target) in coord.items():
        if target is None:
            continue
        row = rows[i]
        val = float(row[mode + "_lo"])
        top = int(row[mode + "_top"])
        baseline = float(row[origin + "_lo"])
        previous = int(row[origin + "_top"])
        correct = val > 0 if pair[0] == target else val < 0
        hit = top == target
        lists[m, o].append((correct, hit))
        result.update(
            dict(
                n=1,
                correct=int(correct),
                hits=int(hit),
                flipped=int(val * baseline < 0),
                changed=int(top != previous),
                unchanged=int(val * baseline > 0 and top == previous and top >= 0),
                ties=int(top < 0 or val == 0),
                JS=float(row[mode + "_js"]),
            )
        )
    require(
        len(lists) == 4 and all(len(items) == 4 for items in lists.values()),
        "task questions",
    )
    result.update(
        dict(
            lists=4,
            four_choice=sum(all(s for s, _ in items) for items in lists.values()),
            four_top=sum(all(s for _, s in items) for items in lists.values()),
        )
    )


def read(folder):
    path = folder / "readouts.csv.gz"
    source = (
        gzip.open(path, "rt", newline="")
        if path.exists()
        else (folder / "readouts.csv").open(newline="")
    )
    plan = l.manifest()
    stats = defaultdict(dict)
    ranks = []
    switches = defaultdict(Counter)
    totals = defaultdict(Counter)
    with source as fp:
        stream = csv.DictReader(fp)
        for ident, pair, seqs in l.batches(plan):
            frame, family, d, q, u, v = ident
            cell = ident[1:]
            coords = physical(ident, pair, seqs, plan["frames"][frame])
            rows = [next(stream) for _ in range(80)]
            for expected, (i, _, _) in coords.items():
                values = rows[i]
                require(
                    list(values.values())[:10] == list(map(str, (*ident, *expected))),
                    "physical coordinates",
                )
            j = {}
            tvalues = {}
            nvalues = {}
            for name, val in rows[0].items():
                if not name.endswith("_lo") or val == "":
                    continue
                mode = name[:-3]
                t, n = components(coords, pair, [float(row[name]) for row in rows])
                tvalues[mode] = t
                nvalues[mode] = n
                j[mode] = t - n
                behavior(rows, coords, pair, mode, totals[cell, mode])
            factors = dict(J=j["clean"], T=tvalues["clean"], N=nvalues["clean"])
            for mode in j:
                ref = base_of(mode)
                factors["j_" + mode] = j[mode]
                factors["e_" + mode] = (j[ref] - j[mode]) / 2
            factors["H"] = (j["h2"] - j["h7"]) / 2
            factors["H_task"] = (tvalues["h2"] - tvalues["h7"]) / 2
            factors["H_null"] = (nvalues["h2"] - nvalues["h7"]) / 2
            if (d, q, u, v) in l.CORNERS:
                effects = [factors[f"e_h{i}"] for i in range(8)]
                largest = max(effects)
                ranks.append(
                    dict(
                        family=family,
                        d=d,
                        q=q,
                        frame=frame,
                        top=effects.index(largest),
                        unique=int(effects.count(largest) == 1),
                        E=largest,
                    )
                )
                for h in ("2", "7"):
                    factors["head_minus_rest_" + h] = (
                        factors["e_h" + h] - factors["e_rest" + h]
                    )
                    factors["K_minus_V_" + h] = factors["e_k" + h] - factors["e_v" + h]
                    factors["KV_minus_sum_" + h] = (
                        factors["e_kv" + h] - factors["e_k" + h] - factors["e_v" + h]
                    )
                for ctrl in ("shift", "soft"):
                    for h in ("", "2", "7"):
                        mode = ctrl + h
                        changes(
                            rows,
                            mode,
                            "h" + h if h else "clean",
                            switches[family, d, q, mode],
                        )
                    factors[ctrl + "_delta_H"] = (
                        j[ctrl + "2"] - j[ctrl + "7"]
                    ) / 2 - factors["H"]
                    factors[ctrl + "_delta_J"] = j[ctrl] - j["clean"]
            stats[cell][frame] = factors
        require(next(stream, None) is None, "trailing input rows")
    return stats, totals, ranks, switches


def contrasts(a, b, c, d):
    return dict(
        query=(a - b + c - d) / 2,
        example=(a + b - c - d) / 2,
        query_minus_example=c - b,
        interaction=(a - b - c + d) / 2,
    )


def coordinates(row):
    return row["family"], *(int(row[k]) for k in ("d", "q", "u", "v"))


def audit_rows(scores, stats, totals):
    modes = {
        (key, k, name[2:])
        for key, frames in stats.items()
        for k, values in frames.items()
        for name in values
        if name.startswith("j_")
    }
    for row in load_columns(scores, "units"):
        coord = coordinates(row)
        k = int(row["frame"])
        m = row["mode"]
        modes.remove((coord, k, m))
        unit = stats[coord][k]
        require(
            near(unit["j_" + m], row["J"]) and near(unit["e_" + m], row["E"]),
            "independent unit",
        )
    require(not modes, "missing units")
    for row in load_columns(scores, "behavior"):
        values = totals.pop((coordinates(row), row["mode"]))
        values["JS"] /= values["n"]
        require(all(near(v, row[k]) for k, v in values.items()), "task readout counts")
    require(not totals, "behavior coverage")


def compare_decisions(scores, wins):
    decision = json.loads((scores / "decision.json").read_bytes())
    for family in l.FAMILIES:
        standard = [wins[family, *c] for c in l.CORNERS]
        first, x, y, last = standard
        diag = first == 7 and last == 2
        pattern = None
        if diag and x and y:
            if x == y:
                pattern = "both_near_for_7" if x == 2 else "both_far_for_2"
            else:
                pattern = "query" if y == 7 else "examples"
        mismatch = []
        for d in (1, 4):
            for q in (1, 4):
                ref = wins[family, d, q, 4 - d, 4 - q]
                for u in (0, 3):
                    for v in (0, 3):
                        h = wins[family, d, q, u, v]
                        if h is None or h != ref:
                            mismatch.append([d, q, u, v])
        expected = dict(
            diagonal_support=diag,
            pattern=pattern,
            anchor_support=bool(pattern) and not mismatch,
            standard=standard,
            anchor_unresolved_or_different=mismatch,
        )
        require(decision[family] == expected, "independent decision")


def run(folder, scores, out):
    stats, totals, ranks, switches = read(folder)
    audit_rows(scores, stats, totals)
    rng = random.Random(2704)
    draws = [rng.choices(range(22), k=22) for _ in range(20000)]
    supplemental = []
    main = {(coordinates(y), y["metric"]): y for y in load_columns(scores, "effects")}
    wins = {}
    for key, frames in stats.items():
        identity = dict(zip(("family", "d", "q", "u", "v"), key, strict=True))
        require(len(frames) == 22, "layout count")
        s = {}
        for name in frames[0]:
            if name.startswith("j_") or (
                name.startswith("e_") and name not in ("e_h2", "e_h7")
            ):
                continue
            bounds = intervals([frames[i][name] for i in range(22)], draws)
            s[name] = bounds
            if name in ("J", "e_h2", "e_h7", "H"):
                row = main[key, name.replace("e_", "E_")]
                require(
                    all(near(v, row[k]) for k, v in bounds.items()),
                    "independent intervals",
                )
            else:
                supplemental.append(dict(**identity, metric=name, **bounds))
        wins[key] = None
        if min(s["J"]["low"], s["e_h2"]["low"], -s["H"]["high"]) > 0:
            wins[key] = 2
        if min(s["J"]["low"], s["e_h7"]["low"], s["H"]["low"]) > 0:
            wins[key] = 7
    compare_decisions(scores, wins)
    for family in l.FAMILIES:
        for metric in ("H", "J"):
            differences = [
                contrasts(*(stats[family, *c][k][metric] for c in l.CORNERS))
                for k in range(22)
            ]
            for name in differences[0]:
                supplemental.append(
                    dict(
                        family=family,
                        d="",
                        q="",
                        u="",
                        v="",
                        metric=metric + "_" + name,
                        **intervals([x[name] for x in differences], draws),
                    )
                )
    out.mkdir(parents=True, exist_ok=True)
    write(out, "checks", supplemental)
    write(out, "head_ranks", ranks)
    write(
        out,
        "numerics",
        [dict(family=f, d=d, q=q, mode=m, **v) for (f, d, q, m), v in switches.items()],
    )
    print(
        "Both decisions, grid bounds, head effects and behavior checked from displayed example IDs."
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("folder", "scores", "out"):
        cli.add_argument(arg, type=Path)
    run(**vars(cli.parse_args()))
