"""Regenerate the development choice, transfer contrasts and precision diagnostics."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heads
import contrast
from heads import require, base
import score

WITH_JS = ("all", "terminal", *heads.NAMES)
TOLERANCE = 1e-8


def lines(folder, meta):
    for k, v in dict(
        experiment="LRC-03H",
        inputs_sha256=heads.INPUTS,
        panels=[heads.spans.PLAN, heads.matched.PLAN],
        step=143000,
        rows=heads.ROWS,
        seed=heads.SEED,
        max_allowed_logit_error=TOLERANCE,
        source_sha256=heads.LIBRARY,
        attention_softmax="float32",
        precision_control="float64",
        weights_sha256=base.MODEL,
        tokenizer_sha256=base.TOKENIZER,
        lock_sha256=base.LOCK,
        device="cpu",
        threads=8,
        dtype="float64",
    ).items():
        require(meta[k] == v, "metadata " + k)
    require(
        meta["started_utc"] <= meta["selected_utc"] <= meta["ended_utc"],
        "selection time",
    )
    raw = folder / "readouts.csv"
    zipped = folder / "readouts.csv.gz"
    require(raw.is_file() != zipped.is_file(), "one raw file")
    h = hashlib.sha256()
    with raw.open("rb") if raw.is_file() else gzip.open(zipped, "rb") as f:
        for i, line in enumerate(f):
            h.update(line)
            if i == heads.SIZE["near"]:
                require(
                    h.hexdigest() == meta["development_sha256"], "development prefix"
                )
            yield line.decode("ascii")
    require(h.hexdigest() == meta["readouts_sha256"], "digest")


def controls(meta, expected, direct):
    for r in meta["control_checks"]:
        panel = r["panel"]
        key = (panel, r["frame"], r["tag"], r["state"])
        require(key in expected, "control row")
        expected.remove(key)
        for label in ("all_positions_error", "source_all_error"):
            if label == "all_positions_error" or panel != "near":
                require(0 <= r[label] <= TOLERANCE, label)
        for label in ("normalizer_clean_max", "normalizer_h_max"):
            if label == "normalizer_clean_max" or panel != "near":
                require(0 <= r[label] < math.inf, label)
    for r in meta["direct_checks"]:
        key = (r["panel"], r["frame"], r["tag"], r["state"], r["mode"])
        require(
            key in direct and 0 <= r["max_abs_logit_error"] <= TOLERANCE, "full row"
        )
        direct.remove(key)
    require(not expected and not direct, "control coverage")


def fields(panel, row, x, y):
    result = {}
    for mode in contrast.MODES:
        raw = [row[mode + "_" + s] for s in ("lo", "top", "js")]
        if mode not in heads.stages(panel):
            require(raw == ["", "", ""], "unused columns")
            continue
        lo = float(raw[0])
        winner = int(raw[1])
        require(math.isfinite(lo) and -1 <= winner < 50304, "numeric")
        require((winner != x or lo > 0) and (winner != y or lo < 0), "winner sign")
        require(bool(raw[2]) == (mode in WITH_JS), "JS flag")
        js = float(raw[2]) if raw[2] else None
        require(js is None or 0 <= js <= math.log(2) + 1e-12, "JS")
        result[mode] = (lo, winner, js)
    return result


def behavior(panel, weights, rows, x, y, h):
    task = [i for i in range(80) if i % 10 < (4 if panel == "four_keys" else 2)]
    events = {}
    for mode in heads.stages(panel):
        active = [rows[i][mode] for i in task]
        baseline = [rows[i]["clean"] for i in task]
        choice = [a[0] * b[0] > 0 for a, b in zip(active, baseline, strict=True)]
        same = [a[1] == b[1] for a, b in zip(active, baseline, strict=True)]
        events[mode] = dict(
            n=len(task),
            hits=sum((x if weights[i] > 0 else y) == rows[i][mode][1] for i in task),
            correct=sum(weights[i] * rows[i][mode][0] > 0 for i in task),
            flipped=sum(a[0] * b[0] < 0 for a, b in zip(active, baseline, strict=True)),
            changed=len(task) - sum(same),
            unchanged=sum(a and b for a, b in zip(choice, same, strict=True)),
            ties=sum(a[0] == 0 or a[1] == -1 for a in active),
            JS=mean(a[2] for a in active) if mode in WITH_JS else "",
        )
        if mode in ("soft64", "h_soft64"):
            ref = "clean" if mode == "soft64" else heads.NAMES[h]
            events[mode]["precision_max"] = max(
                abs(r[mode][0] - r[ref][0]) for r in rows
            )
            events[mode]["precision_top"] = sum(r[mode][1] != r[ref][1] for r in rows)
            events[mode]["precision_sign"] = sum(
                (r[mode][0] > 0, r[mode][0] < 0) != (r[ref][0] > 0, r[ref][0] < 0)
                for r in rows
            )
    return events


def read(folder):
    meta = json.loads((folder / "run.json").read_bytes())
    plans = heads.plans()
    require(heads.inputs(plans) == heads.INPUTS, "input sequences")
    source = csv.reader(lines(folder, meta))
    require(tuple(next(source)) == contrast.HEADER, "header")
    scores = defaultdict(list)
    totals = defaultdict(list)
    expected = set()
    direct = set()
    h = None
    for panel in heads.PANELS:
        seen = set()
        for x, y, batch in heads.batches(panel, plans[panel]):
            k, _, tag, _, state, _ = batch[0][0]
            key = (panel, k, tag, state)
            require(key not in expected, "duplicate batch")
            expected.add(key)
            if k not in seen and k in (0, 43):
                direct.update(
                    (*key, m)
                    for m in ("clean", "all", "h0", "key_kv")
                    if m in heads.stages(panel)
                )
            seen.add(k)
            rows = []
            for ident, _ in batch:
                raw = next(source, None)
                require(
                    raw is not None and raw[:7] == list(map(str, (panel, *ident))),
                    "raw order",
                )
                rows.append(
                    fields(panel, dict(zip(contrast.HEADER, raw, strict=True)), x, y)
                )
            weights = contrast.index(panel, batch)
            values = {
                m: contrast.signed(weights, [r[m][0] for r in rows])
                for m in heads.stages(panel)
            }
            scores[panel, k].append(values)
            for name, event in behavior(panel, weights, rows, x, y, h).items():
                totals[panel, name].append(event)
        if panel == "near":
            choice = contrast.select([v for k in range(44) for v in scores[panel, k]])
            require(choice == meta["selection"], "development selection")
            h = choice["selected"]
    require(
        next(source, None) is None and len(expected) == 528 and len(direct) == 22,
        "row count",
    )
    controls(meta, expected, direct)
    return scores, totals, h


def interval(v, draws):
    require(len(v) == 22 and len(draws) == 20000, "design")
    bs = sorted(math.fsum(v[i] for i in d) / 22 for d in draws)
    loo = [mean(v[:i] + v[i + 1 :]) for i in range(22)]
    return dict(
        estimate=mean(v),
        low=bs[499],
        high=bs[19499],
        positive=sum(t > 0 for t in v),
        loo_min=min(loo),
        loo_max=max(loo),
    )


def summarize(scores, totals, h):
    rng = random.Random(2243)
    draws = [rng.choices(range(22), k=22) for _ in range(20000)]
    effects, behavior, units = [], [], []
    for panel in heads.PANELS:
        stats = defaultdict(list)
        for k in range(22):
            group = scores[panel, k * 2] + scores[panel, k * 2 + 1]
            require(len(group) == (16 if panel == "four_keys" else 4), "unit")
            j = {m: mean(v[m] for v in group) for m in heads.stages(panel)}
            for mode, value in j.items():
                ref = "soft64" if mode == "h_soft64" else "clean"
                e = contrast.effect(j[ref], value)
                stats["J_" + mode].append(value)
                if mode != "clean":
                    stats["E_" + mode].append(e)
                units.append(dict(panel=panel, unit=k, mode=mode, J=value, E=e))
            if panel != "near":
                for metric, v in contrast.criteria(j, h).items():
                    if metric != "J_clean":
                        stats[metric].append(v)
        estimates = {name: interval(v, draws) for name, v in stats.items()}
        effects.extend(
            dict(panel=panel, metric=name, **s) for name, s in estimates.items()
        )
        if panel == "four_keys":
            decision = contrast.decide(h, {k: estimates[k] for k in contrast.CRITERIA})
        for mode in heads.stages(panel):
            group = totals[panel, mode]
            require(len(group) * 80 == heads.SIZE[panel], "batch totals")
            row = dict(panel=panel, mode=mode)
            for name in (
                "n",
                "hits",
                "correct",
                "flipped",
                "changed",
                "unchanged",
                "ties",
            ):
                row[name] = sum(v[name] for v in group)
            row["JS"] = mean(r["JS"] for r in group) if mode in WITH_JS else ""
            for name in ("precision_max", "precision_top", "precision_sign"):
                fun = max if name == "precision_max" else sum
                row[name] = fun(v[name] for v in group) if name in group[0] else ""
            behavior.append(row)
    return units, effects, behavior, decision


def evaluate(folder, out):
    units, effects, events, decision = summarize(*read(folder))
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in (("units", units), ("effects", effects), ("behavior", events)):
        score.save(out / (name + ".csv"), rows)
    (out / "decision.json").write_text(
        json.dumps(decision, indent=2, allow_nan=False) + "\n"
    )
    return decision


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("folder", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    print(json.dumps(evaluate(args.folder, args.out), indent=2))
