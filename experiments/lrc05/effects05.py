"""Report geometry, distributional change and choices separately from directional scores."""

import itertools
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score05 as sc
from score05 import p, require


def lengths(r, a):
    distance = r[a + "_distance"]
    pc = abs(r[a + "_projection"])
    rest = math.sqrt(max(0, distance**2 - pc**2))
    return dict(
        pc=pc,
        random=pc,
        aligned=pc,
        rest=rest,
        full=distance,
        h2=r[a + "_h2_length"],
        h7=r[a + "_h7_length"],
    )


def solo_effects(i, solo):
    edges = []
    moves = []
    for bos, (a, j, k) in itertools.product((0, 1), p.EDGES):
        x, y = solo[bos, j], solo[bos, k]
        js = x[a + "_js_pair"]
        dose = lengths(x, a)
        edges.append(
            dict(
                plane=i,
                bos=bos,
                edge=a,
                left=j,
                right=k,
                top1=x["top"],
                top2=y["top"],
                margin1=x["margin"],
                margin2=y["margin"],
                entropy1=x["entropy"],
                entropy2=y["entropy"],
                js=js,
                distance=dose["full"],
                share=(dose["pc"] / dose["full"]) ** 2,
                word=sc.word(x, y, js),
                near01=sc.word(x, y, js, near=0.01),
                near10=sc.word(x, y, js, near=0.1),
                no_margin=sc.word(x, y, js, margin=0),
            )
        )
        for v, w in ((j, k), (k, j)):
            r = solo[bos, v]
            for m in p.MODES:
                key = a + "_" + m + "_"
                moves.append(
                    dict(
                        plane=i,
                        bos=bos,
                        edge=a,
                        source=v,
                        partner=w,
                        mode=m,
                        distance=dose["full"],
                        step=dose[m],
                        js=r[key + "js"],
                        js_partner=r[key + "js_partner"],
                        top=r[key + "top"],
                        stay=int(r[key + "top"] == r["top"]),
                        arrive=int(r[key + "top"] == solo[bos, w]["top"]),
                    )
                )
    return edges, moves


def behaviors(i, task, plan):
    rows = []
    for q in p.GAPS:
        for kind, nodes in (("corners", range(4)), ("anchors", range(4, 8))):
            items = []
            whole = []
            for f, a, m, o in itertools.product(
                range(p.FRAMES), p.AXES, p.SIGNS, p.SIGNS
            ):
                x, y, _ = p.frame(plan, i, f)["names"]
                events = []
                for v in nodes:
                    sign = p.side(v, a) * m * o
                    if not sign:
                        continue
                    r = task[f, a, "map", m, o, q, v]
                    events.append(
                        (
                            r["lo"] * sign > 0,
                            r["top"] == (x if sign > 0 else y),
                            r["lo"] == 0,
                        )
                    )
                whole.append((all(h[0] for h in events), all(h[1] for h in events)))
                items.extend(events)
            rows.append(
                dict(
                    plane=i,
                    q=q,
                    point_set=kind,
                    queries=len(items),
                    lists=len(whole),
                    binary=sum(h[0] for h in items),
                    top=sum(h[1] for h in items),
                    ties=sum(h[2] for h in items),
                    all_binary=sum(h[0] for h in whole),
                    all_top=sum(h[1] for h in whole),
                )
            )
    return rows


def examples(i, plan, task, q, arm, relation):
    for f, a, m, o, v in itertools.product(
        range(p.FRAMES), p.AXES, p.SIGNS, p.SIGNS, range(4)
    ):
        edge = a if relation == "cross" else ("u" if a == "w" else "w")
        row = task[f, *p.physical(a, arm, m, o), q, v]
        side = m * o * p.side(v, a)
        if arm == "split":
            side *= p.frame(plan, i, f)["split_sign"]
        yield side, row, edge, lengths(row, edge)


def per_plane(i, plan, task):
    """For split and flat, counts of direction use the nominal sign, not an answer key."""
    records = []
    for q, arm, relation in itertools.product(p.GAPS, p.ARMS, ("cross", "hold")):
        group = list(examples(i, plan, task, q, arm, relation))
        n = len(group)
        require(n == 256, "paired interventions")
        clean = fmean(sign * r["lo"] for sign, r, _, _ in group)
        distance = median(d["full"] for *_, d in group)
        share = median((d["pc"] / d["full"]) ** 2 for *_, d in group)
        longer = sum(d["pc"] > d["rest"] for *_, d in group)
        for mode in p.MODES:
            values = []
            change = []
            divergence = []
            down = flipped = tied = changed = unchanged = 0
            for sign, row, edge, dose in group:
                key = edge + "_" + mode + "_"
                lo = row[key + "lo"]
                before = row["lo"]
                values.append(sign * lo)
                change.append(abs(lo - before))
                divergence.append(row[key + "js"])
                down += int((lo - before) * sign < 0)
                flipped += int(lo * before < 0)
                tied += int(lo == 0 or before == 0)
                same = row[key + "top"] == row["top"]
                changed += int(not same)
                unchanged += int(same and lo * before > 0)
            alt = fmean(values)
            records.append(
                dict(
                    plane=i,
                    q=q,
                    arm=arm,
                    relation=relation,
                    mode=mode,
                    n=n,
                    J=clean,
                    after=alt,
                    E=(clean - alt) / 2,
                    down=down,
                    flipped=flipped,
                    tied=tied,
                    changed=changed,
                    unchanged=unchanged,
                    abs_change=fmean(change),
                    JS=fmean(divergence),
                    median_distance=distance,
                    median_step=median(d[mode] for *_, d in group),
                    median_share=share,
                    pc_longer=longer,
                )
            )
    return records


def aggregate(records, draws):
    groups = defaultdict(dict)
    for r in records:
        groups[r["q"], r["arm"], r["relation"], r["mode"]][r["plane"]] = r
    require(len(groups) == 84, "mechanism cells")
    out = []
    heads = []
    for (q, arm, relation, mode), items in groups.items():
        data = [items[k] for k in range(p.N)]
        row = dict(q=q, arm=arm, relation=relation, mode=mode)
        for field in (
            "n",
            "down",
            "flipped",
            "tied",
            "changed",
            "unchanged",
            "pc_longer",
        ):
            row[field] = sum(v[field] for v in data)
        for field in ("J", "after", "E", "abs_change", "JS"):
            row[field] = fmean(v[field] for v in data)
        for field in ("median_distance", "median_step", "median_share"):
            row[field] = median(v[field] for v in data)
        out.append(row)
        if mode == "h7":
            other = groups[q, arm, relation, "h2"]
            diff = [x["E"] - other[x["plane"]]["E"] for x in data]
            stats = sc.interval(diff, draws)
            heads.append(dict(q=q, arm=arm, relation=relation, **stats))
    return out, heads
