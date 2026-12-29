"""Paired factorial attribution. Per-edge observer and independent slot contrast."""

import argparse
import csv
import io
import itertools
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_roles as r
import score06 as sc
import read06
import audit06
import analyze06
from plan_roles import d, p, require
from stats06 import ratios

ROLES = ("answers", "marker", "background")
SEED = 206067000


def read(loc):
    with io.TextIOWrapper(
        read06.read_file(loc, "context.csv"), encoding="ascii", newline=""
    ) as fp:
        rows = csv.reader(fp)
        require(tuple(next(rows)) == r.HEADER, "columns")
        for i in range(r.N):
            measures = {code: {} for code in r.CODES}
            for f in range(8):
                for key in r.keys(i, f):
                    row = next(rows)
                    require(len(row) == 10 and row[:8] == list(map(str, key)), "order")
                    _, _, code, arm, axis, m, o, j = key
                    lo, top = float(row[8]), int(row[9])
                    require(math.isfinite(lo) and 0 <= top < 50304, "output")
                    measures[code][f, axis, arm, m, o, 1, 2, j] = read06.Read(
                        lo, top, 0.0, None, None
                    )
            require(sum(map(len, measures.values())) == r.READS // r.N, "unique")
            yield i, measures
        require(next(rows, None) is None, "extra record")


def contrasts(t, plan, i, arm):
    values = {}
    for bank, axis in itertools.product(range(2), p.AXES):
        point = [[] for _ in range(4)]
        for f in range(4 * bank, 4 * bank + 4):
            fr = p.frame(plan, i, f)
            for m, o in r.SIGNS:
                direction = audit06.recover(
                    fr, p.templates(fr, axis, arm, m, o), axis, arm
                )
                for j in range(4):
                    point[j].append(direction * t[f, axis, arm, m, o, 1, 2, j].lo)
        values[bank, axis] = [math.fsum(entry) / 16 for entry in point]
    return values


def per_edge(t, plan, i, code, solo):
    arms = p.ARMS[:2] if code in r.ENDPOINTS else ("map",)
    checks = {arm: contrasts(t, plan, i, arm) for arm in arms}
    for e, (c, x, y) in enumerate(d.EDGES):
        data = {}
        for arm in arms:
            banks = []
            for bank, letter in enumerate(p.BANKS):
                pair, true = sc.examples(t, plan, i, bank, 1, 2, e, arm)
                result = sc.grade(pair, true, arm == "map")
                banks.append(result)
                other = p.AXES[1 - p.AXES.index(c)]
                for direction, key in ((c, "Gc"), (other, "Gr")):
                    col = checks[arm][bank, direction]
                    require(
                        abs((col[x] - col[y]) / 2 - result[key]) < 1e-11,
                        "slot contrast",
                    )
                    data[f"{letter}_{arm}_{key}"] = result[key]
                if arm == "map":
                    data[f"{letter}_hit"] = result["success"]
            for field in (
                ("success", "axis", "unsigned", "stable")
                if arm == "map"
                else ("axis", "success")
            ):
                data[arm + "_" + field] = int(all(b[field] for b in banks))
        if arm == "map":
            data.update(
                split_axis="",
                split_success="",
                **{f"{b}_split_{key}": "" for b in p.BANKS for key in ("Gc", "Gr")},
            )
        z = solo[i, 2, e]
        yield dict(plane=i, edge=e, code=code, eligible=int(d.eligible(*z)), **data)


def alternatives(j):
    for lo in r.CODES:
        if lo[j] == "L":
            yield lo, lo[:j] + "U" + lo[j + 1 :]


def pattern(edge):
    out = {
        name: sum(
            edge[hi]["map_success"] - edge[lo]["map_success"]
            for lo, hi in alternatives(j)
        )
        for j, name in enumerate(ROLES)
    }
    out.update(
        {a + "_vs_" + b: out[a] - out[b] for a, b in itertools.permutations(ROLES, 2)}
    )
    return out


def record(rows):
    by = {(v["plane"], v["edge"], v["code"]): v for v in rows}
    require(len(by) == len(rows) == r.N * 4 * 8, "factorial coverage")
    values = []
    for i, e in itertools.product(range(r.N), range(4)):
        edge = {k: by[i, e, k] for k in r.CODES}
        high = edge["UUU"]
        n = high["eligible"]
        require({row["eligible"] for row in edge.values()} == {n}, "within-edge gate")
        top = high["map_success"]
        values.append(
            dict(
                plane=i,
                edge=e,
                eligible=n,
                success=top,
                over_lower=top - edge["LLL"]["map_success"],
                over_unsigned=top - high["map_unsigned"],
                over_split=top - high["split_axis"],
                **pattern(edge),
            )
        )
    return values


def decision(records, draws=20000):
    groups = [
        [row for row in records if row["eligible"] and row["plane"] == i]
        for i in range(r.N)
    ]

    def test(columns, mult):
        table = [
            [len(group) * mult, *(sum(v[col] for v in group) for col in columns)]
            for group in groups
        ]
        return ratios(table, columns, SEED, draws)

    pop = test(["success", "over_lower", "over_unsigned", "over_split"], 1)
    roles = test(
        [*ROLES, *(a + "_vs_" + b for a, b in itertools.permutations(ROLES, 2))], 4
    )

    def gate(out, k, minimum=0.0):
        ci = out["estimates"][k]["ci95"]
        return ci is not None and ci[0] > minimum

    count = sum(bool(g) for g in groups)
    checks = dict(
        coverage=pop["n"] >= 144 and count >= 60,
        **{k: gate(pop, k, 0.5 if k == "success" else 0) for k in pop["estimates"]},
    )
    best = [
        a
        for a in ROLES
        if gate(roles, a) and all(gate(roles, a + "_vs_" + b) for b in ROLES if b != a)
    ]
    require(len(best) <= 1, "unique leading role")
    return dict(
        supported=all(checks.values()),
        gates=checks,
        represented=count,
        principal=pop,
        leading=best[0] if best else None,
        role_comparisons=roles,
    )


def tables(data, prompts):
    for k in r.CODES:
        choices = [v for v in prompts if v["code"] == k]
        panel = [v for v in data if v["code"] == k]
        for group in ("all", "eligible"):
            pool = [v for v in panel if group == "all" or v["eligible"]]
            keys = [
                "map_axis",
                "map_success",
                "map_unsigned",
                "map_stable",
                "A_hit",
                "B_hit",
                "split_axis",
                "split_success",
            ]
            yield dict(
                code=k,
                group=group,
                n=len(pool),
                planes=len({v["plane"] for v in pool}),
                **{
                    col: (
                        sum(v[col] for v in pool)
                        if col.startswith("map")
                        or not col.startswith("split")
                        or k in r.ENDPOINTS
                        else ""
                    )
                    for col in keys
                },
                **{
                    col: sum(v[col] for v in choices) if group == "all" else ""
                    for col in ("prompts", "binary", "top")
                },
            )


def switches(data):
    data_by = {(v["plane"], v["edge"], v["code"]): v for v in data}
    for j in range(3):
        for a, b in alternatives(j):
            yield overlap(data_by, ROLES[j], a, b)
    yield overlap(data_by, "all", "LLL", "UUU")


def overlap(rows, name, a, b):
    common = lost = gained = neither = 0
    for i, e in itertools.product(range(r.N), range(4)):
        first = rows[i, e, a]
        if first["eligible"]:
            left, right = first["map_success"], rows[i, e, b]["map_success"]
            common += left * right
            lost += left * (1 - right)
            gained += (1 - left) * right
            neither += (1 - left) * (1 - right)
    return dict(
        role=name,
        before=a,
        after=b,
        common=common,
        lost=lost,
        gained=gained,
        neither=neither,
    )


def calculate(loc, out, obj=None, draws=20000):
    if obj is None:
        obj = r.manifest()
    meta = json.loads((loc / "run.json").read_bytes())
    for name in ("solo.csv", "context.csv"):
        require(read06.digest(loc, name) == meta["sha256"][name], "raw hash")
    base, translate = r.make(obj)
    plans = {
        k: dict(frames=[r.switch(fr, translate, k) for fr in base["frames"]])
        for k in r.CODES
    }
    solo = d.solo_table(loc / "solo.csv", r.N, [2])
    data = []
    choices = []
    for i, measures in read(loc):
        for code, t in measures.items():
            plan = plans[code]
            data.extend(per_edge(t, plan, i, code, solo))
            for row in sc.binary(t, plan, i, 1, 2):
                choices.append(dict(code=code, **row))
    contrast = record(data)
    result = decision(contrast, draws)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in [
        ("edges", data),
        ("choices", choices),
        ("effects", contrast),
        ("switches", list(switches(data))),
        ("summary", list(tables(data, choices))),
    ]:
        analyze06.save(out / (name + ".csv"), rows)
    with (out / "decision.json").open("xb") as fp:
        fp.write(d.encode(result))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("raw", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    print(calculate(args.raw, args.out))
