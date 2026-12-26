"""LRC-05 pre-specified comparisons. The response classifier never sees the cue signs."""

import itertools
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan05 as p
from plan05 import require as require

ORDERS = tuple(itertools.product(p.SIGNS, repeat=2))
DROPS = (None, *range(p.FRAMES))
MATCH = {"different": "same", "near": "opposite"}


def interval(values, draws):
    require(len(values) == p.N and all(map(math.isfinite, values)), "plane estimates")
    boot = sorted(math.fsum(map(values.__getitem__, sample)) / p.N for sample in draws)
    return dict(
        mean=fmean(values),
        low=boot[499],
        high=boot[19499],
        positive=sum(x > 0 for x in values),
    )


def resamples():
    rng = random.Random(2705)
    return [rng.choices(range(p.N), k=p.N) for _ in range(20000)]


def word(left, right, js, margin=0.1, near=0.05):
    if not all(
        2 <= row["top"] <= 50276 and row["margin"] >= margin for row in (left, right)
    ):
        return "uncertain"
    if left["top"] != right["top"]:
        return "different"
    return "near" if js <= near else "far"


def columns(task, frame, axis, arm, q, v):
    return [task[frame, *p.physical(axis, arm, m, o), q, v] for m, o in ORDERS]


def score(rows, orientation=1, field="lo"):
    return (
        orientation
        * math.fsum(r[field] * m * o for r, (m, o) in zip(rows, ORDERS, strict=True))
        / 4
    )


def functions(i, plan, task):
    """F per point. Assignment signs, split and flat are all retained separately."""
    scores = {}
    for f, q, a, v in itertools.product(range(p.FRAMES), p.GAPS, p.AXES, range(8)):
        frame = p.frame(plan, i, f)
        values = {}
        for arm in p.ARMS:
            rows = columns(task, f, a, arm, q, v)
            values[arm] = score(rows, frame["split_sign"] if arm == "split" else 1)
            if arm != "map":
                continue
            sign = p.side(v, a)
            x, y, _ = frame["names"]
            if sign:
                target = [sign * m * o for m, o in ORDERS]
                pairs = list(zip(rows, target, strict=True))
                values.update(
                    binary=sum(r["lo"] * t > 0 for r, t in pairs),
                    tops=sum(r["top"] == (x if t == 1 else y) for r, t in pairs),
                    ties=sum(r["lo"] == 0 for r, t in pairs),
                )
            else:
                values.update(binary=None, tops=None, ties=None)
        scores[f, q, a, v] = values
    return scores


def assignment(i, scores):
    rows = []
    for q, a, b in itertools.product(p.GAPS, p.AXES, range(2)):
        by_arm = defaultdict(list)
        for f in range(b * 4, b * 4 + 4):
            j = {
                arm: fmean(p.side(v, a) * scores[f, q, a, v][arm] for v in range(4))
                for arm in p.ARMS
            }
            for k, v in j.items():
                by_arm[k].append(v)
            by_arm["D"].append(j["map"] - max(abs(j["split"]), abs(j["flat"])))
        rows.append(
            dict(
                plane=i,
                q=q,
                axis=a,
                bank=p.BANKS[b],
                **{k: fmean(t) for k, t in by_arm.items()},
            )
        )
    return rows


def gates(rows, draws):
    stats = []
    passed = {}
    lookup = {(r["plane"], r["q"], r["axis"], r["bank"]): r for r in rows}
    require(len(lookup) == len(rows) == 8 * p.N, "assignment coverage")
    for q in p.GAPS:
        passed[q] = True
        for b, k in itertools.product(p.BANKS, (*p.ARMS, "D")):
            values = [fmean(lookup[i, q, a, b][k] for a in p.AXES) for i in range(p.N)]
            result = interval(values, draws)
            stats.append(dict(q=q, bank=b, measure=k, **result))
            if k in ("map", "D") and result["low"] <= 0:
                passed[q] = False
    return stats, passed


def strength(samples):
    """The sign comes only from the contrasts, never from the vertex geometry."""
    require(len(samples) in (3, 4), "bank size")
    value = median(r["map"] for r in samples)
    if abs(value) < 0.10:
        return value, "weak"
    bound = max(median(abs(r[k]) for r in samples) for k in ("split", "flat"))
    if abs(value) <= bound:
        return value, "control"
    good = sum((r["map"] if value > 0 else -r["map"]) >= 0.05 for r in samples)
    return value, ("ok" if good >= len(samples) - 1 else "scatter")


def similar(x, y):
    return max(abs(x), abs(y)) <= 2 * min(abs(x), abs(y))


def stable(a, b):
    return a[1] == b[1] == "ok" and a[0] * b[0] > 0 and similar(a[0], b[0])


def compare(left, right):
    x, ok = left
    y, other = right
    if ok != "ok" or other != "ok":
        return "inactive"
    if not similar(x, y):
        return "scale"
    return "same" if x * y > 0 else "opposite"


def two_banks(values):
    """Each element is (left endpoint,right endpoint) in one bank."""
    a, b = values
    first = compare(*a)
    second = compare(*b)
    if first not in ("same", "opposite"):
        return first, second, "A_" + first
    if second not in ("same", "opposite"):
        return first, second, "B_" + second
    if not all(stable(u, v) for u, v in zip(a, b, strict=True)):
        return first, second, "transfer"
    return first, second, first


def edge_rows(i, solo, scores):
    rows = []
    for q, a in itertools.product(p.GAPS, p.AXES):
        cache = {}
        for b, v in itertools.product(range(2), range(8)):
            frames = range(4 * b, 4 * b + 4)
            for d in (None, *frames):
                cache[b, v, d] = strength(
                    [scores[f, q, a, v] for f in frames if f != d]
                )

        def val(b, v, d):
            return cache[b, v, d if d is not None and d // 4 == b else None]

        for direction, left, right in p.EDGES:
            x, y = solo[0, left], solo[0, right]
            js = x[direction + "_js_pair"]
            surface = word(x, y, js)
            mid = p.midpoint(left, direction)
            all_values = [
                [(val(b, left, d), val(b, right, d)) for b in range(2)] for d in DROPS
            ]
            ((al, ar), (bl, br)) = all_values[0]
            A, B, both = two_banks(all_values[0])
            ok = both in ("same", "opposite")
            # A survived deletion must be the same response, including endpoint directions.
            deletion = []
            for v in all_values[1:]:
                deletion.append(
                    ok and two_banks(v)[-1] == both and v[0][0][0] * al[0] > 0
                )
            target = MATCH.get(surface)
            robust = all(deletion)
            follows = (
                ok and al[0] * p.side(left, a) > 0 and ar[0] * p.side(right, a) > 0
            )
            center = [val(b, mid, None) for b in range(2)]
            via_midpoint = (
                ok
                and both == "same"
                and stable(*center)
                and all(
                    r[0] * m[0] > 0 and similar(r[0], m[0])
                    for endpoints, m in zip(all_values[0], center, strict=True)
                    for r in endpoints
                )
            )
            rows.append(
                dict(
                    plane=i,
                    q=q,
                    axis=a,
                    edge=direction,
                    left=left,
                    right=right,
                    top1=x["top"],
                    top2=y["top"],
                    margin1=x["margin"],
                    margin2=y["margin"],
                    js=js,
                    word=surface,
                    A1=al[0],
                    A2=ar[0],
                    B1=bl[0],
                    B2=br[0],
                    status_A1=al[1],
                    status_A2=ar[1],
                    status_B1=bl[1],
                    status_B2=br[1],
                    A=A,
                    B=B,
                    replicated=both,
                    leave_one="".join(str(int(x)) for x in deletion),
                    robust=int(robust),
                    candidate=int(target == A),
                    case=int(target == both),
                    retained=int(target == both and robust),
                    oriented=int(follows),
                    mid=mid,
                    A_mid=center[0][0],
                    B_mid=center[1][0],
                    via_midpoint=int(via_midpoint),
                )
            )
    return rows


def decisions(rows, passed):
    out = {}
    for q in p.GAPS:
        arms = [r for r in rows if r["q"] == q]
        require(len(arms) == p.N * 8, "arm count")
        result = dict(assignment_gate=passed[q])
        for h, cond in (("h1", "different"), ("h2", "near")):
            subset = [r for r in arms if r["word"] == cond]
            ids = {
                k: sorted({r["plane"] for r in subset if r[k]})
                for k in ("candidate", "case", "retained")
            }
            result[h] = dict(
                word_edges=len(subset) // 2,
                units=len(subset),
                **{k: sum(r[k] for r in subset) for k in ids},
                planes={k: len(v) for k, v in ids.items()},
                retained_planes=ids["retained"],
                support=bool(passed[q] and len(ids["retained"]) >= 10),
            )
        by_edge = defaultdict(list)
        for r in arms:
            by_edge[r["plane"], r["left"], r["right"]].append(r)
        require(
            len(by_edge) == p.N * 4 and all(len(v) == 2 for v in by_edge.values()),
            "edge count",
        )
        result["cross"] = {}
        for label, check in [
            ("both", lambda t: all(r["replicated"] in ("same", "opposite") for r in t)),
            ("change", lambda t: {r["replicated"] for r in t} == {"same", "opposite"}),
            ("oriented", lambda t: all(r["oriented"] for r in t)),
            (
                "oriented_robust",
                lambda t: all(r["oriented"] and r["robust"] for r in t),
            ),
        ]:
            kept = [k for k, t in by_edge.items() if check(t)]
            result["cross"][label] = dict(
                edges=len(kept), planes=len({k[0] for k in kept})
            )
        out[str(q)] = result
    return out
