"""Post hoc. Does a permutation move the arc boundary while the target stays fixed?"""

from collections import Counter, defaultdict
from itertools import batched
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_c as c
from plan_c import q, require, WIDTHS
from landmarks import rows
from primary import write_csv

FILES = ("pairs.csv", "summary.csv", "widths.csv", "example.csv", "grid.csv")
ARC = 45 - math.degrees(math.asin(q.H0))


def permutation(a, b):
    """Check all twelve four-token records as a multiset, including background."""
    first, second = list(batched(a, 4)), list(batched(b, 4))
    require(
        len(a) == len(b) == 48 and Counter(first) == Counter(second), "same examples"
    )
    changed = [j for j in range(12) if first[j] != second[j]]
    require(
        changed == [1, 2, 3, 4, 7, 8, 9, 10], "background and eight reordered records"
    )
    require(
        sum(x[2] != y[2] for x, y in zip(first, second, strict=True)) == 4,
        "four moved answers",
    )
    return first, second


def agreement(left, right, goal, polarity):
    """Count success differences at the identical 65 query positions."""
    choices = []
    for order in (left, right):
        require(all(t in order for t in q.GRID), "missing common arc point")
        binary, leader = [], []
        for t in q.GRID:
            p, n, u, v = order[t]
            binary.append(polarity * p > 0 and polarity * n < 0)
            leader.append((u, v) == goal)
        choices.append((binary, leader))
    result = {}
    for kind, a, b in zip(("binary", "leader"), *choices, strict=True):
        diff = [t for t, u, v in zip(q.GRID, a, b, strict=True) if u != v]
        result[kind + "_different"] = len(diff)
        result[kind + "_first"] = diff[0] if diff else ""
        result[kind + "_end"] = int(a[-1] != b[-1])
    return result


def gap(a, b):
    """Minimum distance between closed intervals in ticks."""
    return max(0, max(a[0], b[0]) - min(a[1], b[1]))


def paired(rows_a, rows_b, entry_a, entry_b, old):
    # The original entry intervals are each one tick wide.
    a, b = entry_a, entry_b
    ab = gap((a - 1, a), (b - 1, b))
    report = dict(gap_ticks=ab, gap_degrees=ab * ARC / q.LIMIT)
    for w in WIDTHS:
        bounds = [c.bounds(t - 1, w) for t in (a, b)]
        same = True
        for obs, entry, ends, previous in zip(
            (rows_a, rows_b), (a, b), bounds, old, strict=True
        ):
            for i, t in enumerate(ends):
                same &= (
                    obs[entry - 1 + i][2:] == obs[t][2:] == previous[entry - 1, w, t]
                )
        report[f"both{w}"] = int(same)
        report[f"apart{w}"] = int(gap(*bounds) > 0)
    return report


def summarize(ordered):
    results, checks = [], []
    for (style, subset), pairs in sorted(ordered.items()):
        group = dict(style=style, subset=subset)
        report = dict(**group, frames=len(pairs) // 2, comparisons=len(pairs))
        for kind in ("binary", "leader"):
            k = kind + "_different"
            report[k] = sum(r[k] > 0 for r in pairs)
            report[kind + "_positions"] = sum(r[k] for r in pairs)
            report[kind + "_end"] = sum(r[kind + "_end"] for r in pairs)
        singles = [r for r in pairs if "gap_ticks" in r]
        spans = [r["gap_degrees"] for r in singles]
        report.update(
            both_01=len(singles),
            apart=sum(x > 0 for x in spans),
            median_gap_degrees=median(spans) if spans else "",
        )
        results.append(report)
        for w in WIDTHS:
            same = [r for r in singles if r[f"both{w}"]]
            checks.append(
                dict(
                    **group,
                    width=w,
                    both_01=len(singles),
                    same_both=len(same),
                    same_and_apart=sum(r[f"apart{w}"] for r in same),
                )
            )
    return results, checks


def data_by_id(data):
    obs, old = defaultdict(dict), defaultdict(dict)
    for r in rows(data, "arc"):
        trial, t = int(r["trial"]), int(r["tick"])
        require(t not in obs[trial], "repeated point")
        obs[trial][t] = (
            float(r["lo_p"]),
            float(r["lo_n"]),
            int(r["top_p"]),
            int(r["top_n"]),
        )
    for r in rows(data, "widths"):
        if r["path"] == "arc":
            key = int(r["left"]), int(r["width"]), int(r["tick"])
            trial = int(r["trial"])
            require(key not in old[trial], "repeated comparison")
            old[trial][key] = int(r["top_p"]), int(r["top_n"])
    return obs, old


def derive(data, out):
    frames, items, _, _ = q.manifest()
    obs, old = data_by_id(data)
    traces = {int(r["trial"]): r for r in rows(data, "trials") if r["path"] == "arc"}
    tables, example, grid = [], [], []
    groups = defaultdict(list)
    for key, cells in items.items():
        frame = frames[key]
        for s in (1, -1):
            a, b = sorted(
                (label for label in cells if label.polarity == s),
                key=lambda lab: -lab.m,
            )
            require(
                (a.m, b.m, a.o, b.o) == (1, -1, s, -s) and (a.X, a.Y) == (b.X, b.Y),
                "same target",
            )
            first, second = permutation(
                *(
                    q.old.stem(frame, "short", ("map", label.m, label.o))
                    for label in (a, b)
                )
            )
            goal = (a.X, a.Y) if s == 1 else (a.Y, a.X)
            u, v = a.trial, b.trial
            ta, tb = traces[u], traces[v]
            group = a.style, "zero" if a.zero else "active"
            rec = dict(
                style=a.style,
                subset=group[1],
                plane=a.plane,
                frame=a.frame,
                polarity=s,
                want_p=goal[0],
                want_n=goal[1],
                trial_a=u,
                trial_b=v,
                lead_a=ta["leader"],
                lead_b=tb["leader"],
                **agreement(obs[u], obs[v], goal, s),
            )
            if ta["leader"] == tb["leader"] == "01":
                ma, mb = int(ta["first_leader"]), int(tb["first_leader"])
                for t, k in ((u, ma), (v, mb)):
                    require(
                        obs[t][k - 1][2:] != goal and obs[t][k][2:] == goal,
                        "joint entry",
                    )
                rec.update(
                    first_a=ma,
                    first_b=mb,
                    **paired(obs[u], obs[v], ma, mb, (old[u], old[v])),
                )
            tables.append(rec)
            groups[group].append(rec)
            if u in (4346, 1987):
                for trial in (u, v):
                    for j in q.GRID:
                        pos, neg, p, n = obs[trial][j]
                        g = s * (pos - neg) / 2
                        bias = abs((pos + neg) / 2)
                        grid.append(
                            dict(
                                trial=trial,
                                tick=j,
                                angle=45 - ARC * (1 - j / q.LIMIT),
                                want_p=goal[0],
                                want_n=goal[1],
                                top_p=p,
                                top_n=n,
                                success=int((p, n) == goal),
                                g=g,
                                abs_b=bias,
                                margin=g - bias,
                            )
                        )
            if (u, v) == (4346, 5319):
                for i, (ex_a, r) in enumerate(zip(first, second, strict=True), start=1):
                    example.append(
                        dict(
                            position=i,
                            key_4346=ex_a[0],
                            answer_4346=ex_a[2],
                            key_5319=r[0],
                            answer_5319=r[2],
                        )
                    )
    require(
        len(tables) == 1920 and len(example) == 12 and len(grid) == 260,
        "reordering coverage",
    )
    summary, checks = summarize(groups)
    fields = dict.fromkeys(next(r for r in tables if "gap_ticks" in r), "")
    out.mkdir()
    for name, content in zip(
        FILES,
        ([fields | r for r in tables], summary, checks, example, grid),
        strict=True,
    ):
        write_csv(out, name, content)


if __name__ == "__main__":
    derive(c.DATA, Path(sys.argv[1]))
