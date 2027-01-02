"""Descriptive traces. Count measured transitions, not interpolated roots."""

import argparse
from collections import Counter, defaultdict
import csv
from itertools import batched, pairwise
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as q
from plan import GRID, GUARD, LIMIT, PATHS, require
from primary import hit, target, write_csv
from readings import lines, panel
from transitions import changes, descend, requested, sign

EPS = 1e-7
FILES = (
    "trials.csv",
    "events.csv",
    "episodes.csv",
    "delay.csv",
    "components.csv",
    "switches.csv",
    "secants.csv",
    "density.csv",
    "profile.csv",
    "comparisons.csv",
    "routes.csv",
    "examples.csv",
)


def middles(z):
    if not z:
        return None, None, None
    vals = sorted(z)
    return median(vals), vals[math.ceil(0.9 * len(vals)) - 1], vals[-1]


def strata(lab):
    yield "all"
    yield "zero" if lab.zero else "active"
    if lab.matched:
        yield "matched"
    if lab.focus != "-":
        yield lab.focus + "_only"


def quantities(lab, path, r):
    s = lab.sign(path)
    g = s * (r.pos - r.neg) / 2
    b = (r.pos + r.neg) / 2
    delta = min(s * r.pos, -s * r.neg)
    require(abs((g - abs(b)) - delta) < 1e-10, "margin identity")
    return g, abs(b), delta


def sequence(lab, path, obs, starts, top):
    def success(k):
        return hit(lab, path, obs[k], top)

    first = success(0)
    flips = [h + 1 for h in starts if success(h) != success(h + 1)]
    n = len(flips)
    end = success(LIMIT)
    require(end == (first + n) % 2, "unpaired pass")
    start = 0 if first else (flips[0] if flips else -1)
    exit_tick = next((k for k in flips if k > start), -1)
    code = "".join(str((first + j) % 2) for j in range(n + 1))
    return dict(first=start, first_exit=exit_tick, status=code, flips=flips)


def episodes(seq):
    word = seq["status"]
    times = len(word) - 1
    return dict(
        pairs=1,
        always=int(word == "1"),
        never=int(word == "0"),
        enter=int(word == "01"),
        leave=int(word == "10"),
        island=int(word == "010"),
        hole=int(word == "101"),
        multiple=int(times > 2),
        at_start=int(word[0]),
        at_end=int(word[-1]),
        ever=int("1" in word),
        entries=word.count("01"),
        losses=word.count("10"),
        returns=int("101" in word),
        any_loss=int("10" in word),
        same_ends_changed_inside=int(times > 0 and word[0] == word[-1]),
        missed_by_end=int("1" in word and word[-1] == "0"),
    )


def lag(b, t):
    i, j = b["first"], t["first"]
    if i < 0:
        require(j < 0, "top precedes binary")
        return "neither"
    if j < 0:
        return "binary_only"
    require(j >= i, "invalid order")
    if i == j:
        return "same_at_start" if i == 0 else "same_later"
    return "later_episode" if 0 < b["first_exit"] < j else "within_episode"


def parts(lab, path, obs, binary):
    first = binary["first"]
    if first <= 0:
        return "-", None, None
    g0, b0, m0 = quantities(lab, path, obs[0])
    g1, b1, m1 = quantities(lab, path, obs[first])
    require(m0 <= 0 < m1, "binary entry")
    bucket = {
        (True, True): "either",
        (True, False): "difference",
        (False, True): "bias",
        (False, False): "together",
    }
    return bucket[g1 > b0, g0 > b1], g1 - g0, b0 - b1


def regrid(obs):
    # Reconstruct the fixed 65-point screen and its children inside a denser trace.
    narrow = changes(obs, GRID)
    while requested(narrow):
        narrow = descend(obs, narrow)
    return {i for i, j in narrow}


def density(lab, path, obs, starts, totals):
    if not lab.deep(path):
        return
    first = regrid(obs)
    require(first <= set(starts), "incompatible dense screen")
    groups = []
    if path == "arc" and lab.systematic:
        groups.append("systematic")
    if lab.focus != "-" or lab.trial in q.SPECIAL:
        groups.append("selected")
    for group in groups:
        for metric in ("state", "binary", "leader", "both", "both_top"):

            def at(k):
                row = obs[k]
                if metric == "state":
                    return row.state()
                if metric == "binary":
                    return row.state()[:2]
                if metric == "leader":
                    return row[2:4]
                return hit(lab, path, row, metric == "both_top")

            found = {k for k in starts if at(k) != at(k + 1)}
            counts = {}
            for n in (1, 4, 16, 32, 64, 512):
                ticks = GUARD[:: 512 // n]
                counts["grid" + str(n)] = sum(
                    at(a) != at(b) for a, b in pairwise(ticks)
                )
            totals[lab.style, path, group, metric].update(
                dict(
                    pairs=1,
                    **counts,
                    refined64=len(found & first),
                    refined512=len(found),
                    extra=len(found - first),
                    with_extra=int(bool(found - first)),
                )
            )


def validate_detail(record, side, lab, prev):
    lo, leader, second, gap, other, over = record
    require(
        all(math.isfinite(x) for x in (lo, gap, over))
        and all(0 <= idx < 50304 for idx in (leader, second, other)),
        "invalid close record",
    )
    require(
        other not in (lab.X, lab.Y) and leader != second and gap > 0, "invalid runner"
    )
    if leader in (lab.X, lab.Y):
        require(
            over > 0
            and math.isclose(gap, min(abs(lo), over), abs_tol=1e-10, rel_tol=0),
            "best candidate margin",
        )
        require(second in (lab.X, lab.Y, other), "runner ID")
        if abs(abs(lo) - over) > 1e-10:
            require((second == other) == (over < abs(lo)), "runner kind")
    else:
        require(leader == other and over < 0 and gap <= -over + 1e-10, "outside winner")
        if second in (lab.X, lab.Y):
            require(
                abs(gap + over) <= 1e-10 and (lo > 0) == (second == lab.X),
                "candidate follows",
            )
    err = abs(lo - prev[side])
    require(
        err <= 1e-8 and sign(lo) == sign(prev[side]) and leader == prev[2 + side],
        "close vs raw",
    )
    return err


def checked_frames(data, iterator=panel):
    """Match both sides of every archived bracket, plus all dense replay coordinates."""
    receipt = json.loads((data / "run.json").read_bytes())
    direct = []
    maxerr = 0.0
    with lines(data, "close.csv") as fp:
        records = csv.reader(fp)
        require(tuple(next(records)) == q.CLOSE, "replay header")
        for frame in batched(iterator(data), 4):
            prefix = frame[0][0]
            key = prefix.plane, prefix.style, prefix.frame
            checks = q.full_index(*key)
            details = defaultdict(list)
            for paths in ([p for p in PATHS if p != "split"], ["split"]):
                for path in paths:
                    if checks is not None:
                        direct.append([*key, path, "grid", checks, 0, 6])
                    if prefix.frame == 0:
                        first = next(
                            (
                                (lab.cell, edges[path][0])
                                for lab, _, edges in frame
                                if edges[path]
                            ),
                            None,
                        )
                        if first:
                            direct.append([*key, path, "edge", *first, 4])
                for lab, obs, edges in frame:
                    for path in paths:
                        for k in edges[path]:
                            for side in range(2):
                                row = next(records)
                                require(
                                    len(row) == len(q.CLOSE)
                                    and row[:4]
                                    == list(map(str, (lab.trial, path, k, side))),
                                    "close identity",
                                )
                                js = float(row[4])
                                require(0 <= js <= math.log(2) + 1e-12, "adjacent JS")
                                pair = []
                                for j in range(2):
                                    lo, top, next_id, gap, other, over = row[
                                        5 + 6 * j : 11 + 6 * j
                                    ]
                                    node = (
                                        float(lo),
                                        int(top),
                                        int(next_id),
                                        float(gap),
                                        int(other),
                                        float(over),
                                    )
                                    maxerr = max(
                                        maxerr,
                                        validate_detail(
                                            node, side, lab, obs[path][k + j]
                                        ),
                                    )
                                    pair.append(node)
                                details[lab.cell, path, k].append((js, *pair))
            for lab, obs, edges in frame:
                yield lab, obs, edges, details
        require(next(records, None) is None, "extra close record")
    require(maxerr == receipt["max_bracket_dL"], "replay maximum")
    q.ev.check_direct(receipt, direct)
    grid = sum(x[-1] for x in direct if x[4] == "grid")
    extra = sum(x[-1] for x in direct if x[4] == "edge")
    require(
        grid == 720
        and extra <= 11520
        and grid + extra
        == receipt["direct_prompts"]
        == receipt["reference_cache_prompts"],
        "dense budget",
    )
    total = 2 * receipt["pairs"] + 4 * receipt["brackets"] + 2 * (grid + extra)
    if receipt.get("experiment") == "LRC-08C":
        total += 86016 + 16 * receipt["brackets"]
    require(total == receipt["total_prompts"] <= q.MAX_Q, "total budget")


def events(lab, path, obs, starts, details, wr, stats):
    side_changes = [[], []]
    count, jumps, flips, ids = stats
    count["traces"] += 1
    count["brackets"] += len(starts)
    X, Y = lab.X, lab.Y
    for k in starts:
        low, high = obs[k], obs[k + 1]
        a, b = low.state(), high.state()
        meta = [
            hit(lab, path, row, flag) for flag in (False, True) for row in (low, high)
        ]
        require(len(details[lab.cell, path, k]) == 2, "two close probes")
        for j, (jump, u, v) in enumerate(details[lab.cell, path, k]):
            binary = a[j] != b[j]
            top = a[j + 2] != b[j + 2]
            if not (binary or top):
                continue
            if binary:
                side_changes[j].append(k)
            left, right = a[j + 2], b[j + 2]
            outsider0 = left not in (X, Y)
            outsider1 = right not in (X, Y)
            if not top:
                require(outsider0 and outsider1, "fixed candidate won across flip")
            if top and not (outsider0 or outsider1):
                require(binary, "candidate swap without sign change")
            small_b = binary and min(abs(u[0]), abs(v[0])) <= EPS
            small_t = top and min(u[3], v[3]) <= EPS
            count.update(
                dict(
                    changes=1,
                    binary=int(binary),
                    leader=int(top),
                    simultaneous=int(binary and top),
                    hidden_binary=int(binary and not top),
                    leader_only=int(top and not binary),
                    candidate_swap=int(top and not (outsider0 or outsider1)),
                    into_other=int(top and not outsider0 and outsider1),
                    from_other=int(top and outsider0 and not outsider1),
                    other_swap=int(top and outsider0 and outsider1),
                    tiny_binary=int(small_b),
                    tiny_leader=int(small_t),
                )
            )
            jumps.append(jump)
            if binary:
                flips.append(jump)
            if top:
                ids.append(jump)
            wr.writerow(
                (
                    lab.trial,
                    path,
                    k,
                    j,
                    a[j],
                    b[j],
                    left,
                    right,
                    int(small_b),
                    int(small_t),
                    *meta,
                    jump,
                )
            )
    return side_changes


def secants(obs, side_changes, totals):
    count, deltas = totals
    for j, ks in enumerate(side_changes):
        count["queries"] += 1
        count["multiple"] += int(len(ks) > 1)
        if not ks:
            continue
        count["moves"] += 1
        u, v = obs[0][j], obs[LIMIT][j]
        count["hidden"] += int(sign(u) == sign(v))
        if sign(u) * sign(v) < 0 and len(ks) == 1:
            est = u / (u - v)
            err = abs(est - (ks[0] + 0.5) / LIMIT)
            deltas.append(err)
            count["within5"] += int(err <= 0.05)


def tally(lab, obs, profiles, align):
    """Unselected 65-point totals. No endpoint gets extra weight after refinement."""
    for k in GRID:
        for path, trace in obs.items():
            r = trace[k]
            goal = target(lab, path)
            s = lab.sign(path)
            a, b = r.pos * s > 0, r.neg * s < 0
            c, d = r[2] == goal[0], r[3] == goal[1]
            outside = sum(t not in goal for t in r[2:4])
            reversed_top = r[2:4] == goal[::-1]
            g, bias, delta = quantities(lab, path, r)
            require(
                (delta > 0) == (a and b) and (not (c and d) or (a and b)),
                "binary vs top",
            )
            cnt, gs, bs, js = profiles[lab.style, path, k]
            cnt.update(
                dict(
                    pairs=1,
                    binary=int(a) + int(b),
                    leader=int(c) + int(d),
                    both=int(a and b),
                    both_top=int(c and d),
                    reverse=int(r.pos * s < 0 and r.neg * s > 0),
                    top_reverse=int(reversed_top),
                    outside=outside,
                    binary_ties=int(r.pos == 0) + int(r.neg == 0),
                )
            )
            gs.append(g)
            bs.append(bias)
            js.append(r.js)
        outer = obs["AB"][k].state()
        inner = obs["CD"][k].state()
        radial = obs["ray"][k].state()
        for j in range(4):
            h = outer[j] != inner[j]
            theta = outer[j] != radial[j]
            align[lab.style, "binary" if j < 2 else "leader"].update(
                dict(
                    queries=1,
                    distance_miss=int(h),
                    angle_miss=int(theta),
                    only_distance_miss=int(h and not theta),
                    only_angle_miss=int(theta and not h),
                    both_miss=int(theta and h),
                )
            )


def routes(lab, obs, summary, out):
    for group in strata(lab):
        for kind in ("binary", "leader"):
            top = kind == "leader"
            passing = {path: "1" in summary[path, kind]["status"] for path in PATHS}
            a, b, c, d = [
                hit(lab, path, obs[path][k], top)
                for path, k in (("AB", 0), ("AB", LIMIT), ("CD", 0), ("CD", LIMIT))
            ]
            out[lab.style, group, kind].update(
                dict(
                    pairs=1,
                    A=a,
                    B=b,
                    C=c,
                    D=d,
                    AB=int(passing["AB"]),
                    AC=int(passing["AC"]),
                    BD=int(passing["BD"]),
                    CD=int(passing["CD"]),
                    arc=int(passing["arc"]),
                    either_alone=int(passing["AB"] or passing["AC"]),
                    neither_alone=int(not passing["AB"] and not passing["AC"]),
                    hidden_AB=int(not a and not b and passing["AB"]),
                    hidden_AC=int(not a and not c and passing["AC"]),
                    hidden_arc=int(not a and not d and passing["arc"]),
                )
            )


def example_rows(lab, path, obs, starts):
    picks = {0, LIMIT, *[h + offset for h in starts for offset in (0, 1)]}
    for k in sorted(picks):
        r = obs[k]
        g, b, delta = quantities(lab, path, r)
        u, v = target(lab, path)
        yield dict(
            trial=lab.trial,
            path=path,
            tick=k,
            X=lab.X,
            Y=lab.Y,
            expected_p=u,
            expected_n=v,
            lo_p=r.pos,
            lo_n=r.neg,
            top_p=r.top_p,
            top_n=r.top_n,
            g=g,
            abs_b=b,
            min_margin=delta,
            js=r.js,
        )


def unpack(d, columns):
    return [dict(zip(columns, k, strict=True), **v) for k, v in sorted(d.items())]


def write_summaries(
    out, status, lags, drivers, switches, sec, den, profiles, align, route, eg
):
    write_csv(
        out, "episodes.csv", unpack(status, ["style", "subset", "path", "metric"])
    )
    write_csv(out, "delay.csv", unpack(lags, ["style", "subset", "path"]))
    measures = []
    for (s, group, path), (ct, gs, bs) in sorted(drivers.items()):
        measures.append(
            dict(
                style=s,
                subset=group,
                path=path,
                **ct,
                median_gain_g=median(gs) if gs else None,
                median_drop_abs_b=median(bs) if bs else None,
            )
        )
    write_csv(out, "components.csv", measures)
    collected = []
    for (s, path), (cnt, jumps, flips, ids) in sorted(switches.items()):
        row = dict(style=s, path=path, **cnt)
        require(
            cnt["changes"] == cnt["binary"] + cnt["leader"] - cnt["simultaneous"],
            "changes",
        )
        require(
            cnt["leader"]
            == sum(
                cnt[k]
                for k in ("into_other", "from_other", "other_swap", "candidate_swap")
            ),
            "leader transitions",
        )
        for kind, v in (("all", jumps), ("binary", flips), ("leader", ids)):
            for suf, n in zip(("median", "p90", "max"), middles(v), strict=True):
                row[kind + "_js_" + suf] = n
        collected.append(row)
    write_csv(out, "switches.csv", collected)
    results = []
    for (s, path), (ct, d) in sorted(sec.items()):
        med, high, worst = middles(d)
        results.append(
            dict(
                style=s,
                path=path,
                **ct,
                eligible=len(d),
                median_abs_error=med,
                p90_abs_error=high,
                max_abs_error=worst,
            )
        )
    write_csv(out, "secants.csv", results)
    write_csv(out, "density.csv", unpack(den, ["style", "path", "subset", "metric"]))
    write_csv(
        out,
        "profile.csv",
        [
            dict(
                style=s,
                path=p,
                tick=k,
                **c,
                median_g=median(gs),
                median_abs_b=median(bs),
                median_js=median(js),
            )
            for (s, p, k), (c, gs, bs, js) in sorted(profiles.items())
        ],
    )
    write_csv(out, "comparisons.csv", unpack(align, ["style", "metric"]))
    write_csv(out, "routes.csv", unpack(route, ["style", "subset", "metric"]))
    write_csv(out, "examples.csv", eg)


def switch_stats():
    names = "traces brackets changes binary leader simultaneous hidden_binary leader_only candidate_swap into_other from_other other_swap tiny_binary tiny_leader"
    return Counter(dict.fromkeys(names.split(), 0)), [], [], []


def derive(data, out):
    out.mkdir(exist_ok=True, parents=True)
    status = defaultdict(Counter)
    lags = defaultdict(
        lambda: Counter(
            pairs=0,
            neither=0,
            binary_only=0,
            same_at_start=0,
            same_later=0,
            within_episode=0,
            later_episode=0,
        )
    )
    drivers = defaultdict(
        lambda: (Counter(entries=0, difference=0, bias=0, together=0, either=0), [], [])
    )
    switches = defaultdict(switch_stats)
    sec = defaultdict(
        lambda: (Counter(queries=0, multiple=0, moves=0, hidden=0, within5=0), [])
    )
    den = defaultdict(Counter)
    profiles = defaultdict(lambda: (Counter(), [], [], []))
    align = defaultdict(Counter)
    route = defaultdict(Counter)
    eg = []
    with (
        (out / "events.csv").open("x", encoding="ascii", newline="") as evt,
        (out / "trials.csv").open("x", encoding="ascii", newline="") as trial,
    ):
        event = csv.writer(evt, lineterminator="\n")
        tw = csv.writer(trial, lineterminator="\n")
        event.writerow(
            "trial path left side sign0 sign1 top0 top1 tiny_binary tiny_leader pass0 pass1 lead0 lead1 jump_js".split()
        )
        tw.writerow(
            "trial style plane frame path points brackets binary first_binary leave_binary leader first_leader leave_leader delay sufficient gain_g drop_abs_b".split()
        )
        for lab, obs, edges, details in checked_frames(data):
            tally(lab, obs, profiles, align)
            summary = {}
            for path, trace in obs.items():
                starts = edges[path]
                key = lab.style, path
                density(lab, path, trace, starts, den)
                moved = events(lab, path, trace, starts, details, event, switches[key])
                secants(trace, moved, sec[key])
                binary = sequence(lab, path, trace, starts, False)
                top = sequence(lab, path, trace, starts, True)
                summary[path, "binary"] = binary
                summary[path, "leader"] = top
                bucket, gain, drop = parts(lab, path, trace, binary)
                category = lag(binary, top)
                for subset in strata(lab):
                    group = lab.style, subset, path
                    status[*group, "binary"].update(episodes(binary))
                    status[*group, "leader"].update(episodes(top))
                    lags[group]["pairs"] += 1
                    lags[group][category] += 1
                    counts, gvals, bvals = drivers[group]
                    if bucket != "-":
                        counts["entries"] += 1
                        counts[bucket] += 1
                        gvals.append(gain)
                        bvals.append(drop)
                tw.writerow(
                    (
                        lab.trial,
                        lab.style,
                        lab.plane,
                        lab.frame,
                        path,
                        len(trace),
                        len(starts),
                        binary["status"],
                        binary["first"],
                        binary["first_exit"],
                        top["status"],
                        top["first"],
                        top["first_exit"],
                        category,
                        bucket,
                        gain,
                        drop,
                    )
                )
                if lab.trial in q.SPECIAL:
                    eg.extend(example_rows(lab, path, trace, starts))
            routes(lab, obs, summary, route)
    write_summaries(
        out, status, lags, drivers, switches, sec, den, profiles, align, route, eg
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("data", type=Path)
    cli.add_argument("out", type=Path)
    opt = cli.parse_args()
    derive(opt.data, opt.out)
