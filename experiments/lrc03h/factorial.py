"""Explore the four complementary placements of one pair in C and H."""

import csv
import gzip
import math
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heads
from heads import require, matched
import score

SIGNS = ((1, 1, 1, 1), (1, 1, -1, -1), (1, -1, 1, -1), (1, -1, -1, 1))


def components(v):
    """Mean, key placement, answer placement and their interaction."""
    result = tuple(
        math.fsum(w * x for w, x in zip(s, v, strict=True)) / 4 for s in SIGNS
    )
    for i, value in enumerate(v):
        fitted = math.fsum(t * s[i] for s, t in zip(SIGNS, result, strict=True))
        require(abs(fitted - value) < 1e-10, "exact reconstruction")
    _, key, answer, m = result
    for bit, term in ((2, key), (1, answer)):
        direct = mean(abs(v[i] - v[i ^ bit]) for i in (0, 3))
        require(abs(direct - 2 * max(abs(term), abs(m))) < 1e-10, "edge identity")
    return result


def group_contrasts(q, keys):
    a, b = keys
    return tuple(tuple((r[t, a][0] - r[t, b][0]) / 2 for r in q) for t in "pq")


def contrast(q, group):
    # q contains the same four placement states for all eight queries.
    unchanged = all(
        len({((lo > 0) - (lo < 0), top) for lo, top in (r[t, z] for r in q)}) == 1
        for t, z in product("pq", "abcd")
    )
    left, right = [group_contrasts(q, g) for g in ("ab", "cd")[:: 1 - 2 * group]]
    d = tuple((a - b) / 2 for a, b in zip(*left, strict=True))
    b, k, a, m = components(d)
    signs = {((v > 0) - (v < 0), top) for r in q for v, top in r.values()}
    same_choice = len({v for v, top in signs}) == 1 and all(v != 0 for v, top in signs)
    same_winners = (
        same_choice and len(signs) == 1 and all(top != -1 for v, top in signs)
    )
    row = dict(
        unchanged=int(unchanged),
        fixed_choice=int(same_choice),
        fixed_both=int(same_winners),
        D0=d[0],
        D1=d[1],
        D2=d[2],
        D3=d[3],
        interaction=m,
        positive=int(m > 0),
        all_correct=int(all(x * s > 0 for x, s in zip(d, SIGNS[3], strict=True))),
        abs_mean=abs(b),
        abs_key=abs(k),
        abs_answer=abs(a),
        abs_interaction=abs(m),
    )

    def strength(values):
        p, q = map(components, values)
        return [abs(i) + abs(j) for i, j in zip(p, q, strict=True)]

    target, control = strength(left), strength(right)
    for i, key in enumerate(("key", "answer", "interaction"), 1):
        row["points_" + key] = (
            int(target[i] > control[i]) + int(target[i] >= control[i])
        ) / 2
    return row


def collect(folder, modes):
    contexts = defaultdict(lambda: defaultdict(dict))
    with gzip.open(folder / "readouts.csv.gz", "rt", newline="") as fp:
        for r in csv.DictReader(fp):
            intervention = "panel" in r
            if (
                r.get("panel", "four_keys") != "four_keys"
                or r.get("task", r.get("family")) != "opposed"
                or r["query"] not in list("abcd")
            ):
                continue
            d, order, t = r["tag"].split("_")
            fields = (
                ("frame", "state1", "state2")
                if intervention
                else ("k", "state_ab", "state_cd")
            )
            k, ab, cd = (int(r[n]) for n in fields)
            for mode in modes:
                ref = mode + "_" if intervention else ""
                table = contexts[int(d), mode][k, order, ab, cd]
                index = t, r["query"]
                require(index not in table, "duplicate query")
                table[index] = (float(r[ref + "lo"]), int(r[ref + "top"]))
    return contexts


def blocks(table):
    require(
        len(table) == 1408 and all(len(v) == 8 for v in table.values()), "full lists"
    )
    for k, order, group, other in product(
        range(44), matched.ORDERS, range(2), range(4)
    ):
        rows = [table[k, order, *(s, other)[:: 1 - 2 * group]] for s in range(4)]
        yield (k, order, group, other), rows, contrast(rows, group)


def summarize(records):
    n = len(records)
    units = defaultdict(list)
    for key, r in records:
        units[key[0] // 2].append(r["interaction"])
    row = dict(
        n=n, units=len(units), positive_units=sum(mean(x) > 0 for x in units.values())
    )
    for name in (
        "positive",
        "all_correct",
        "points_key",
        "points_answer",
        "points_interaction",
        "interaction",
        "abs_mean",
        "abs_key",
        "abs_answer",
        "abs_interaction",
    ):
        avg = name == "interaction" or name.startswith("abs_")
        row[name] = (mean if avg else sum)(r[name] for _, r in records) if n else ""
    return row


def export(c, h, out):
    results = []
    details = []
    for source, folder, gaps, modes in (
        ("C", c, matched.DIST, ("clean",)),
        ("H", h, (4,), heads.stages("four_keys")),
    ):
        contexts = collect(folder, modes)
        with (folder / "single.csv").open(newline="") as fp:
            signed = {
                (int(r["gap"]), r["mode"]): float(r["signed_mean"])
                for r in csv.DictReader(fp)
                if r["view"] == "odds" and r["task"] == "opposed"
            }
        for d, mode in product(gaps, modes):
            rows = [(idx, r) for idx, q, r in blocks(contexts.pop((d, mode)))]
            require(len(rows) == 704, "quartets")
            for (frame, order, group, other), obs in rows:
                details.append(
                    dict(
                        source=source,
                        gap=d,
                        mode=mode,
                        frame=frame,
                        order=order,
                        group=group,
                        other=other,
                        **obs,
                    )
                )
            for subset in ("all", "unchanged", "fixed_choice", "fixed_both"):
                current = [(idx, r) for idx, r in rows if subset == "all" or r[subset]]
                values = summarize(current)
                if subset == "all":
                    require(
                        abs(values["interaction"] - signed[d, mode]) < 1e-10,
                        "single mean",
                    )
                results.append(
                    dict(source=source, gap=d, mode=mode, subset=subset, **values)
                )
        require(not contexts, "extra panel")
    score.save(out, results)
    score.save(out.with_name("quartets.csv"), details)


if __name__ == "__main__":
    export(matched.HERE / "data", Path(sys.argv[1]), Path(sys.argv[2]))
