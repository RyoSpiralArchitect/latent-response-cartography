"""Precommitted decision. Only candidate differences and list signs enter observe()."""

import hashlib
import itertools
import sys
from pathlib import Path
from typing import NamedTuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel06 as h  # noqa: F401
from panel06 import d, p, require
from stats06 import avg, ratios

EPS = 1e-7
PRIMARY = (1, 2)
CELLS = tuple(itertools.product(p.SIGNS, repeat=2))


class Guess(NamedTuple):
    signed: int
    polarity: int
    unsigned: int
    singles: tuple
    G: tuple
    U: tuple


def pick(x, y):
    # Index of larger magnitude, or -1 for no choice.
    return 0 if abs(x) - abs(y) > EPS else (1 if abs(y) - abs(x) > EPS else -1)


def observe(pair):
    delta = [[(x - y) * 0.5 for x, y, _ in col] for col in pair]
    G = tuple(
        avg(g * r[-1] for g, r in zip(ds, col, strict=True))
        for ds, col in zip(delta, pair, strict=True)
    )
    U = tuple(avg(map(abs, ds)) for ds in delta)
    single = tuple(pick(*row) for row in zip(*delta, strict=True))
    choice = pick(*G)
    sign = 0 if choice < 0 else (1 if G[choice] > 0 else -1)
    return Guess(choice, sign, pick(*U), single, G, U)


def hidden(i, e):
    return hashlib.sha256(f"06b/{i}/{e}".encode()).digest()[0] % 2


def examples(t, plan, i, bank, q, k, e, arm):
    _, pos, neg = d.EDGES[e]
    answer = []
    order = p.AXES[:: (-1 if hidden(i, e) else 1)]
    for a in order:
        records = []
        for f in range(4 * bank, 4 * bank + 4):
            orient = p.frame(plan, i, f)["split_sign"] if arm == "split" else 1
            for m, o in CELLS:
                key = (f, *p.physical(a, arm, m, o), q, k)
                records.append((t[*key, pos].lo, t[*key, neg].lo, m * o * orient))
        answer.append(records)
    return answer, order.index(d.EDGES[e][0])


def grade(pair, truth, leave):
    g = observe(pair)
    correct = g.signed == truth
    both = correct and g.polarity == 1
    stable = both
    if leave:
        for j in range(4):
            trial = observe([col[: 4 * j] + col[4 * j + 4 :] for col in pair])
            stable = stable and trial.signed == truth and trial.polarity == 1
    return dict(
        Gc=g.G[truth],
        Gr=g.G[1 - truth],
        Uc=g.U[truth],
        Ur=g.U[1 - truth],
        axis=int(correct),
        positive=int(g.G[truth] > EPS),
        success=int(both),
        unsigned=int(g.unsigned == truth),
        single=g.singles.count(truth),
        tie=int(g.signed == -1),
        tie_u=int(g.unsigned == -1),
        stable=int(stable) if leave else "",
    )


def predict(t, plan, i, e, q, k):
    b = []
    for bank in range(2):
        metrics = {}
        for arm in p.ARMS:
            records, j = examples(t, plan, i, bank, q, k, e, arm)
            metrics[arm] = grade(records, j, arm == "map")
        b.append(metrics)

    def joint(arm, name):
        return int(all(v[arm][name] for v in b))

    return dict(
        success=joint("map", "success"),
        axis=joint("map", "axis"),
        positive=joint("map", "positive"),
        unsigned=joint("map", "unsigned"),
        stable=joint("map", "stable"),
        split=joint("split", "axis"),
        split_positive=joint("split", "success"),
        flat=int(joint("flat", "tie") and joint("flat", "tie_u")),
    ), b


def context(t, e, q, k):
    axis, x, y = d.EDGES[e]
    same = top = close = robust = 0
    distances = []
    for f, a, (m, o) in itertools.product(range(8), p.AXES, CELLS):
        prefix = (f, a, "map", m, o, q, k)
        u, v = t[*prefix, x], t[*prefix, y]
        same += int(u.lo * v.lo > 0)
        top += int(u.top == v.top)
        distance = u[3 + p.AXES.index(axis)]
        distances.append(distance)
        close += int(distance <= 0.05)
        robust += int(d.eligible(u.top, v.top, u.margin, v.margin, distance))
    return dict(
        same_binary=same,
        same_top=top,
        close=close,
        robust=robust,
        max_context_js=max(distances),
        unchanged=int(min(same, top, close) == 64),
        strict=int(min(same, robust) == 64),
    )


def classify(t, plan, solo, i, e, q, k):
    z = solo[i, k, e]
    ax, pos, neg = d.EDGES[e]
    hits, banks = predict(t, plan, i, e, q, k)
    row = dict(
        plane=i,
        q=q,
        k=k,
        edge=e,
        axis_name=ax,
        P=pos,
        N=neg,
        top_p=z[0],
        top_n=z[1],
        margin_p=z[2],
        margin_n=z[3],
        js=z[4],
        eligible=int(d.eligible(*z)),
        **hits,
        **context(t, e, q, k),
    )
    for label, b in zip(p.BANKS, banks, strict=True):
        for arm, values in b.items():
            for field, value in values.items():
                if value != "":
                    row[f"{label}_{arm}_{field}"] = value
    return row


def decision(records, draws=20000):
    counts = [[0, 0, 0, 0] for _ in range(d.N)]
    for r in records:
        if (r["q"], r["k"]) == PRIMARY and r["eligible"]:
            a = counts[r["plane"]]
            a[0] += 1
            a[1] += r["success"]
            a[2] += r["success"] - r["unsigned"]
            a[3] += r["success"] - r["split"]
    boot = ratios(
        counts, ["success", "minus_unsigned", "minus_split"], 206061800, draws
    )
    planes = sum(n[0] > 0 for n in counts)

    def above(name, level):
        interval = boot["estimates"][name]["ci95"]
        return interval is not None and interval[0] > level

    gates = dict(
        coverage=boot["n"] >= 192 and planes >= 80,
        flat=all(r["flat"] for r in records),
        no_empty=boot["empty"] == 0,
        rate=above("success", 0.5),
        unsigned=above("minus_unsigned", 0),
        split=above("minus_split", 0),
    )
    return dict(supported=all(gates.values()), gates=gates, represented=planes, **boot)


def binary(t, plan, i, q, k):
    result = []
    for bank in range(2):
        count = choice = top = 0
        for f, a, (m, o), j in itertools.product(
            range(4 * bank, 4 * bank + 4), p.AXES, CELLS, range(4)
        ):
            z = t[f, a, "map", m, o, q, k, j]
            target = m * o * p.side(j, a)
            count += 1
            choice += int(target * z.lo > 0)
            top += int(z.top == p.frame(plan, i, f)["names"][int(target < 0)])
        require(count == 128, "prompt count")
        result.append(
            dict(
                plane=i,
                q=q,
                k=k,
                bank=p.BANKS[bank],
                prompts=count,
                binary=choice,
                top=top,
            )
        )
    return result
