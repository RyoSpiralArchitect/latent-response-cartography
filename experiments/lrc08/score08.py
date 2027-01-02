"""Join the frozen responses to the prespecified trial inventory and the 07d archive."""

import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan08 as a
from plan08 import old, p, require
import effects08
import audit07
import decode07
import score07
import score_reuse as previous

SOURCE = "33a64c8787d701b73f9f3e2c2b46d21d94ccc83986febe06666429921649cc2e"
OVERLAP = {
    mode + "_" + method: key + "_" + method
    for mode, key in (("small", "A"), ("wide", "D"))
    for method in a.METHODS
}
TABLES = (
    "summary.csv",
    "groups.csv",
    "effects.csv",
    "paths.csv",
    "subsets.csv",
    "decision.json",
)


def membership():
    folder = old.HERE / "audit"
    require(p.base.digest(folder / "source.csv") == SOURCE, "source inventory")
    rows = {int(row["plane"]): row["status"] for row in audit07.rows(folder, "source")}
    require(
        set(rows) == set(a.GROUPS)
        and Counter(rows.values()) == {"unchanged": 52, "changed": 25, "empty": 19},
        "source strata",
    )
    return rows


def parse(row):
    pos, neg = map(float, row[2:4])
    left, right = map(int, row[4:6])
    js = float(row[6])
    require(
        math.isfinite(pos)
        and math.isfinite(neg)
        and 0 <= js <= math.log(2) + 1e-12
        and 0 <= left < 50304
        and 0 <= right < 50304,
        "invalid response",
    )
    return pos, neg, left, right, js


def check_replay(old_pair, new_pair):
    delta = max(abs(a1 - b1) for a1, b1 in zip(old_pair[:2], new_pair[:2], strict=True))
    js = abs(old_pair[4] - new_pair[4])

    def decisions(z):
        return (
            z[2],
            z[3],
            decode07.sign(z[0]),
            decode07.sign(z[1]),
            decode07.decode(*z[:2]),
        )

    require(
        delta <= 1e-8 and js <= 1e-10 and decisions(old_pair) == decisions(new_pair),
        "07d replay",
    )
    return delta, js


def check_raw(folder):
    receipt = json.loads((folder / "run.json").read_bytes())
    for name in a.RAW:
        require(
            old.read06.digest(folder, name) == receipt["sha256"][name],
            "raw digest " + name,
        )


def overlap():
    check_raw(old.DATA)
    for row in old.read.reading(old.DATA, "output", old.a.OUTPUT):
        if row[1] in OVERLAP:
            yield int(row[0]), OVERLAP[row[1]], parse(row)


def validate_trial(src, bits, t, zero):
    obs = {}
    for key in sorted(a.ACTIONS):
        row = next(src)
        pred = next(bits)
        require(row[:2] == [str(t), key] == pred[:2], "record identity")
        pair = parse(row)
        pos, neg, top_p, top_n, js = pair
        found = [decode07.decode(pos, neg), decode07.sign(pos), decode07.sign(neg)]
        require(list(map(int, pred[2:])) == found, "saved prediction")
        if zero:
            require(
                abs(pos - neg) <= 1e-8
                and top_p == top_n
                and js <= 1e-12
                and found[0] == 0
                and found[1] == found[2],
                "fallback",
            )
            if obs:
                check_replay(next(iter(obs.values())), pair)
        obs[key] = pair
    return obs


def evaluate(obs, s, x, y):
    pos, neg, top_p, top_n, js = obs
    count = audit07.count(pos, neg, top_p, top_n, x, y, s, 1)
    g = s * (pos - neg) / 2
    bias = (pos + neg) / 2
    require(
        count["hit"] == int(g > 1e-7)
        and count["both"] == int(g > abs(bias))
        and count["reverse"] == int(g < -abs(bias)),
        "decision geometry",
    )
    return count, (g, abs(bias), js)


def trace(paths, subs, style, status, rows):
    silent = rows["A_read"]["silent"]
    categories = ["all", "zero" if status == "empty" else "active"]
    if status == "unchanged":
        categories.append("source_unchanged")
        if silent:
            categories.append("both_unchanged")
    for method in a.METHODS:
        for cat in categories:
            for name in a.PRIMARY:
                subs[style, cat, method, name].update(rows[name + "_" + method])
            for metric in ("both_top", "top_reverse", "both", "reverse"):
                flags = tuple(rows[name + "_" + method][metric] for name in a.PRIMARY)
                paths[style, cat, method, metric][flags] += 1


def join(folder, bits):
    panels, ids, acts, plan = a.manifest()
    source = membership()
    require(
        plan["zeros"] == [i for i in a.GROUPS if source[i] == "empty"],
        "fallback groups",
    )
    check_raw(folder)
    labels = old.read.reading(folder, "labels", old.LABELS)
    outputs = old.read.reading(folder, "output", old.a.OUTPUT)
    preds = old.read.reading(bits, "predictions", decode07.HEADER)
    before = old.read.reading(old.DATA, "labels", old.LABELS)
    shared = overlap()
    replay = dict(pairs=0, max_abs_L=0.0, max_abs_JS=0.0)
    groups = defaultdict(Counter)
    dist = defaultdict(list)
    paths = defaultdict(Counter)
    subsets = defaultdict(Counter)
    for t in range(a.COUNT):
        key = ids[t]
        i, f, (style, arm, *_) = key
        expected = a.label(t, key, panels[style][i, f])
        require(next(labels) == list(map(str, expected)), "label order or polarity")
        s, x, y = expected[-3:]
        obs = validate_trial(outputs, preds, t, not any(acts[i]["read"]))
        if t < old.COUNT:
            require(next(before) == list(map(str, expected)), "changed 07d list")
            seen = set()
            for _ in OVERLAP:
                ident, action, pair = next(shared)
                require(ident == t and action not in seen, "archive match")
                seen.add(action)
                delta, js = check_replay(pair, obs[action])
                replay["max_abs_L"] = max(replay["max_abs_L"], delta)
                replay["max_abs_JS"] = max(replay["max_abs_JS"], js)
                replay["pairs"] += 1
        scored = {}
        for action, pair in obs.items():
            name, method = a.ACTIONS[action]
            z, diag = evaluate(pair, s, x, y)
            scored[action] = z
            groups[i, style, arm, method, name].update(z)
            dist[style, arm, method, name].append(diag)
        if arm == "map":
            trace(paths, subsets, style, source[i], scored)
    require(
        all(
            next(src, None) is None for src in (labels, outputs, preds, before, shared)
        ),
        "extra records",
    )
    require(
        replay["pairs"] == 24576
        and len(groups) == len(a.GROUPS) * len(a.STYLES) * len(a.ARMS) * len(a.ACTIONS)
        and all(row["pairs"] == 16 for row in groups.values()),
        "panel coverage",
    )
    require(
        subsets["short", "both_unchanged", "read", "A"]["pairs"] == 807,
        "old matched subset",
    )
    return groups, dist, paths, subsets, replay


def reports(groups, dist, paths, subs):
    summary, details = [], []
    for style, arm, method, q in itertools.product(a.STYLES, a.ARMS, a.METHODS, a.GRID):
        key = style, arm, method, q.name
        meta = dict(style=style, arm=arm, method=method, setting=q.name)
        total = Counter()
        for i in a.GROUPS:
            z = groups[i, *key]
            total.update(z)
            if q.name in a.PRIMARY:
                details.append(dict(plane=i, **meta, **z))
        g, b, js = zip(*dist[key], strict=True)
        require(len(g) == total["pairs"] == 1536, "condition denominator")
        summary.append(
            dict(
                **meta,
                **total,
                median_g=median(g),
                median_abs_b=median(b),
                median_js=median(js),
            )
        )
    subrows = [
        dict(style=s, subset=cat, method=k, setting=name, **z)
        for (s, cat, k, name), z in sorted(subs.items())
    ]
    patterns = []
    for (s, cat, k, metric), counts in sorted(paths.items()):
        require(sum(counts.values()) == subs[s, cat, k, "A"]["pairs"], "path counts")
        for j, q in enumerate(a.PRIMARY):
            require(
                sum(v for flags, v in counts.items() if flags[j])
                == subs[s, cat, k, q][metric],
                "path margin",
            )
        for flags in itertools.product((0, 1), repeat=4):
            patterns.append(
                dict(
                    style=s,
                    subset=cat,
                    method=k,
                    metric=metric,
                    **dict(zip(a.PRIMARY, flags, strict=True)),
                    pairs=counts[flags],
                )
            )
    return summary, details, patterns, subrows


def calculate(folder, bits, out, draws=a.DRAW_COUNT):
    groups, dist, paths, subs, comparison = join(folder, bits)
    summary, details, patterns, subrows = reports(groups, dist, paths, subs)
    effects, result = effects08.analyze(groups, draws)
    result["overlap_07d"] = comparison
    result["predictions_sha256"] = old.read06.digest(bits, "predictions.csv")
    out.mkdir(exist_ok=True, parents=True)
    for file, rows in zip(
        TABLES[:-1], (summary, details, effects, patterns, subrows), strict=True
    ):
        score07.write(out / file, rows)
    with (out / "decision.json").open("xb") as fp:
        fp.write(old.r.d.encode(result))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=("predict", "score"))
    cli.add_argument("raw", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.step == "predict":
        previous.predict(args.raw, args.out / "predictions.csv")
    else:
        print(calculate(args.raw, args.raw, args.out))
