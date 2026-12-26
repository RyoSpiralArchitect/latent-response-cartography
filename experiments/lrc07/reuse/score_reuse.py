"""Join already saved blind predictions. All stages count all 96 groups."""

import argparse
from collections import Counter, defaultdict
import itertools
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_reuse as d
from plan_reuse import require, a, r, read, p, read06
import audit07
import score07 as orig
import score_words as s
import decode07
from stats06 import ratios

METRICS = ("binary", "leader", "hit")
REFERENCES = ("turn", "next", "broken", "inconsistent")
CHECK = {
    "hit": "rank",
    "binary": "binary",
    "both": "both",
    "reverse": "reverse",
    "leader": "top",
    "both_top": "top_both",
    "top_reverse": "top_reverse",
    "reversed_top": "reversed_top",
}
MODES = {mode + "_" + method: (mode, method) for mode, method in d.MODES_BY_METHOD}


def predict(loc, path):
    # The decoder only receives the two logit differences on one anonymous trial.
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "output.csv"
        with read06.read_file(loc, "output.csv") as inp, src.open("xb") as out:
            shutil.copyfileobj(inp, out)
        decode07.run(src, path)


def confirm(pred, pair, polarity, x, y):
    lo, hi, u, v = pair
    bit, bp, bn = pred
    require(
        all(math.isfinite(z) for z in (lo, hi)) and 0 <= u < 50304 and 0 <= v < 50304,
        "output",
    )
    require((bp, bn) == (decode07.sign(lo), decode07.sign(hi)), "binary signs")
    a1 = audit07.count(*pair, x, y, polarity, 1)
    a2 = s.matches(pair, 1, polarity, x, y)
    require(all(a1[k] == a2[z] for k, z in CHECK.items()), "counts")
    require(bit * polarity == 2 * a1["hit"] + a1["tie"] - 1, "blind result")
    a1["same_binary"] = int(bp == bn != 0)
    a1["same_top"] = int(u == v)
    a1["reverse_binary"] = s.matches(pair, -1, polarity, x, y)["binary"]
    return a1


def join(loc, bits, panel, actions):
    meta = json.loads((loc / "run.json").read_bytes())
    for name in d.RAW:
        require(read06.digest(loc, name) == meta["sha256"][name], "raw hash")
    outs = read.reading(loc, "output", a.OUTPUT)
    labels = read.reading(loc, "labels", d.LABELS)
    guesses = orig.rows(bits, a.DUAL)
    groups = defaultdict(Counter)
    ids = d.assignments()
    for trial in range(d.COUNT):
        i, f, (style, arm, m, o) = ids[trial]
        fr = panel[i, f]
        x, y = fr["names"][:2]
        sign = d.answer(fr, style, (arm, m, o))
        expected = [trial, i, f, style, arm, m, o, sign, x, y]
        require(next(labels) == list(map(str, expected)), "wrong list or answer")
        for key in sorted(MODES):
            mode, method = MODES[key]
            row = next(outs)
            pred = next(guesses)
            require(row[:2] == pred[:2] == [str(trial), key], "prediction ID")
            pair = (*map(float, row[2:4]), *map(int, row[4:6]))
            js = float(row[6])
            require(0 <= js <= math.log(2) + 1e-12, "JS")
            score = confirm(tuple(map(int, pred[2:])), pair, sign, x, y)
            if not any(actions[i][method]):
                require(
                    score["tie"] and pair[2] == pair[3] and js <= 1e-12, "zero response"
                )
            groups[i, style, mode, method, arm].update(score)
    require(all(next(src, None) is None for src in (outs, labels, guesses)), "extras")
    require(
        len(groups) == 96 * 2 * 3 * 6 * 2
        and all(g["pairs"] == 16 for g in groups.values()),
        "groups",
    )
    return groups


def reports(groups):
    by_group = []
    total = []
    for style, mode, method, arm in itertools.product(
        d.STYLES, d.MODES, d.METHODS, r.ARMS
    ):
        acc = Counter()
        ident = dict(style=style, mode=mode, method=method, arm=arm)
        for i in d.GROUPS:
            value = groups[i, style, mode, method, arm]
            by_group.append(dict(plane=i, **ident, **value))
            acc.update(value)
        total.append(dict(**ident, **acc))
    return total, by_group


def unit(metric):
    return 2 if metric == "hit" else 1


def estimate(table, names, div, draws):
    res = ratios(table, names, d.SEED, draws)
    for k, item in res["estimates"].items():
        weight = div[k]
        require(item["count"] % weight == 0, "integer count")
        item["count"] //= weight
        item["denominator"] = res["n"] // weight
    return res


def decision(groups, style, mode, draws=20000):
    values = []
    weights = {}
    for i in d.GROUPS:
        main = groups[i, style, mode, "read", "map"]
        controls = [groups[i, style, mode, key, "map"] for key in REFERENCES[:-1]] + [
            groups[i, style, mode, "read", "split"]
        ]
        strongest = groups[i, style, mode, "strongest", "map"]
        row = {}
        for metric in METRICS:
            raw = main[metric]
            series = {
                "rate": raw,
                **{
                    key: raw - z[metric]
                    for key, z in zip(REFERENCES, controls, strict=True)
                },
                "strongest": raw - strongest[metric],
            }
            if metric == "leader":
                series.update(
                    reverse=raw - main["reversed_top"],
                    both=main["both_top"] - main["top_reverse"],
                )
            for name, count in series.items():
                key = metric + "_" + name
                weights[key] = w = 2 if name == "both" else unit(metric)
                row[key] = count * w
        values.append([32, *row.values()])
    stats = estimate(values, list(weights), weights, draws)
    gates = {}
    for metric in METRICS:
        tests = {}
        for key in (
            *REFERENCES,
            *(("reverse", "both") if metric == "leader" else ("rate",)),
        ):
            tests[key] = stats["estimates"][metric + "_" + key]["ci95"][0] > (
                0.5 if key == "rate" else 0.0
            )
        gates[metric] = dict(supported=all(tests.values()), criteria=tests)
    stats["gates"] = gates
    return stats


def formats(groups, mode, draws=20000):
    rows = []
    for i in d.GROUPS:
        a1, a2 = [groups[i, s, mode, "read", "map"] for s in d.STYLES]
        b1, b2 = [groups[i, s, mode, "turn", "map"] for s in d.STYLES]
        rows.append(
            [
                32,
                *[(a1[k] - a2[k]) * unit(k) for k in METRICS],
                a1["binary"] - a2["binary"] - b1["binary"] + b2["binary"],
            ]
        )
    keys = [*METRICS, "interaction"]
    return estimate(rows, keys, {k: unit(k) for k in keys}, draws)


def compare(groups, draws=20000):
    grades = {
        style: {mode: decision(groups, style, mode, draws) for mode in d.MODES}
        for style in d.STYLES
    }
    changes = {mode: formats(groups, mode, draws) for mode in d.MODES}
    primary = grades["short"]["wide"]["gates"]["binary"]["supported"]
    stronger = primary and all(
        changes["wide"]["estimates"][m]["ci95"][0] > 0
        for m in ("binary", "interaction")
    )
    return dict(
        primary=primary, stronger=stronger, settings=grades, short_minus_padded=changes
    )


def calculate(loc, bits, out, draws=20000):
    acts, _ = d.replay()
    groups = join(loc, bits, d.manifest(), acts)
    summ, details = reports(groups)
    result = compare(groups, draws)
    result["predictions_sha256"] = p.base.digest(bits)
    out.mkdir(exist_ok=True, parents=True)
    orig.write(out / "summary.csv", summ)
    orig.write(out / "groups.csv", details)
    with (out / "decision.json").open("xb") as fp:
        fp.write(r.d.encode(result))
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=("predict", "score"))
    cli.add_argument("raw", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.step == "predict":
        predict(args.raw, args.out / "predictions.csv")
    else:
        z = calculate(args.raw, args.raw / "predictions.csv", args.out)
        print("Primary, stronger", z["primary"], z["stronger"])
        print(
            {
                s: {
                    m: {k: y["supported"] for k, y in v["gates"].items()}
                    for m, v in modes.items()
                }
                for s, modes in z["settings"].items()
            }
        )
