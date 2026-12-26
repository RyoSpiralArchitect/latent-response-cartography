"""Additional same-edge summaries from the locked LRC-06b observations."""

import csv
import itertools
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze06
from analyze06 import d, p, h, require, sc, read06

BUDGETS = {
    "one": (0,),
    "reverse_m": (0, 2),
    "reverse_o": (0, 1),
    "one_frame": range(4),
    "two_frames": range(8),
    "all": range(16),
}
LEVELS = ("exact", "0.001", "0.01", "0.1", "binary", "leader")


def level(z, xy):
    x = z.lo
    return (
        x,
        round(x, 3),
        round(x, 2),
        round(x, 1),
        int(x > 0) - int(x < 0),
        int(z.top == xy[0]) - int(z.top == xy[1]),
    )


def summaries(t, plan, i, k, e, bank):
    c, x, y = d.EDGES[e]
    r = "u" if c == "w" else "w"
    values = []
    for a in (c, r):
        records = []
        for f in range(bank * 4, bank * 4 + 4):
            xy = p.frame(plan, i, f)["names"][:2]
            for m, o in sc.CELLS:
                key = f, a, "map", m, o, 1, k
                left = level(t[*key, x], xy)
                right = level(t[*key, y], xy)
                records.append(
                    tuple(
                        (lft - rgt) * m * o / 2
                        for lft, rgt in zip(left, right, strict=True)
                    )
                )
        values.append(records)
    for name, ids in BUDGETS.items():
        for j, label in enumerate(LEVELS):
            g, control = (sc.avg(rows[idx][j] for idx in ids) for rows in values)
            delta = abs(g) - abs(control)
            yield (
                name,
                label,
                int(delta > sc.EPS),
                int(delta > sc.EPS and g > 0),
                int(abs(delta) <= sc.EPS),
            )


def compare(rows):
    for k in (2, 5):
        require(sum(k == kk for _, kk, _ in rows) == 512, "same-edge pool")
    keep = [
        (z, rows[i, 5, e])
        for (i, k, e), z in rows.items()
        if k == 2 and z["eligible"] == "1" and rows[i, 5, e]["eligible"] == "1"
    ]
    pairs = [
        (float(a[b + "_map_Gc"]), float(f[b + "_map_Gc"]))
        for a, f in keep
        for b in p.BANKS
    ]

    def overlap(x, y):
        return sum(a["success"] == x and f["success"] == y for a, f in keep)

    return dict(
        edges=len(keep),
        both=overlap("1", "1"),
        quarter_only=overlap("1", "0"),
        small_only=overlap("0", "1"),
        neither=overlap("0", "0"),
        paired=len(pairs),
        same_sign=sum(g * s > 0 for g, s in pairs),
        amplitude_quarter=median(abs(g) for g, _ in pairs) if pairs else None,
        amplitude_small=median(abs(y) for _, y in pairs) if pairs else None,
        scaled_error=median(abs(g - 8 * w) for g, w in pairs) if pairs else None,
    )


def calculate(loc, out, plan):
    with (out / "edges.csv").open("r", encoding="ascii", newline="") as fp:
        rows = {
            (int(z["plane"]), int(z["k"]), int(z["edge"])): z
            for z in csv.DictReader(fp)
            if z["q"] == "1"
        }
    result = compare(rows)
    with (out / "trace.json").open("xb") as fp:
        fp.write(d.encode(result))
    cols = (
        "edges",
        "axis_A",
        "axis_B",
        "axis_both",
        "success_A",
        "success_B",
        "success_both",
        "abstain_either",
    )
    groups = {
        (k, name, b, precision): [0] * len(cols)
        for k, name, b, precision in itertools.product(
            h.STEPS, ("all", "eligible", "common"), BUDGETS, LEVELS
        )
        if name != "common" or k != 0
    }
    for i, table in read06.panels(loc):
        for k, e in itertools.product(h.STEPS, range(4)):
            z = rows[i, k, e]
            pools = ["all"]
            if z["eligible"] == "1":
                pools.append("eligible")
                if k != 0 and rows[i, 7 - k, e]["eligible"] == "1":
                    pools.append("common")
            a, b = (summaries(table, plan, i, k, e, n) for n in range(2))
            for (method, label, ac, ag, at), (method2, label2, bc, bg, bt) in zip(
                a, b, strict=True
            ):
                require(method == method2 and label == label2, "paired budget")
                counts = (1, ac, bc, ac * bc, ag, bg, ag * bg, int(at or bt))
                if method == "all" and label == "exact":
                    require(
                        int(z["axis"]) == ac * bc and int(z["success"]) == ag * bg,
                        "full-resolution trace",
                    )
                for pool in pools:
                    cur = groups[k, pool, method, label]
                    for j, v in enumerate(counts):
                        cur[j] += v
    analyze06.save(
        out / "resolution.csv",
        [
            dict(
                k=k,
                subset=pool,
                budget=b,
                inputs=4 * len(BUDGETS[b]),
                resolution=level,
                **dict(zip(cols, values, strict=True)),
            )
            for (k, pool, b, level), values in groups.items()
        ],
    )
    return result


if __name__ == "__main__":
    print(calculate(Path(sys.argv[1]), Path(sys.argv[2]), h.manifest()))
