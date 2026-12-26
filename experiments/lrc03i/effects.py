"""LRC-03I. Score reciprocal swaps, fixed query pairs and three-position Shapley values."""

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
import pairs
from pairs import base, require, gap, spans
import score

NBOOT = 20000
TOL = 1e-8


def metadata(folder):
    meta = json.loads((folder / "run.json").read_text())
    for name, value in dict(
        experiment="LRC-03I",
        inputs_sha256=pairs.INPUTS,
        panels=[gap.PLAN, spans.PLAN],
        step=143000,
        rows=pairs.ROWS,
        seed=pairs.SEED,
        max_allowed_logit_error=TOL,
        weights_sha256=base.MODEL,
        tokenizer_sha256=base.TOKENIZER,
        lock_sha256=base.LOCK,
        device="cpu",
        threads=8,
        dtype="float64",
    ).items():
        require(meta[name] == value, "metadata " + name)
    return meta


def lines(folder, meta):
    raw = folder / "readouts.csv"
    zipped = folder / "readouts.csv.gz"
    require(raw.is_file() != zipped.is_file(), "one raw input")
    h = hashlib.sha256()
    with raw.open("rb") if raw.is_file() else gzip.open(zipped, "rb") as f:
        for line in f:
            h.update(line)
            yield line.decode("ascii")
    require(h.hexdigest() == meta["readouts_sha256"], "raw digest")


def check_records(meta, expected):
    for group, keys in expected.items():
        seen = set()
        for row in meta[group]:
            ident = tuple(row[k] for k in ("frame", "kind", "tag", "panel", "swap"))
            require(
                ident not in seen and 0 <= row["max_abs_logit_error"] <= TOL,
                "numerical control",
            )
            seen.add(ident)
        require(seen == keys, "check coverage " + group)


def shapley(j):
    return {
        r: (j["clean"] - j[r]) / 3 + sum(j[t] for t in pairs.POS if r != t) / 6
        for r in pairs.POS
    }


def aligned(v):
    """Eight entries ordered as (aP,bP,aQ,bQ) for M=+1 then M=-1."""
    signs = (1, -1, -1, 1, -1, 1, 1, -1)
    return tuple(s * z for s, z in zip(signs, v, strict=True))


def response(v):
    u = aligned(v)
    s = [(u[i] + u[i + 1]) / 2 for i in range(0, 8, 2)]
    return mean(s), int(min(s) > 0), int(max(s) < 0)


def both(values):
    return sum(int(all(values[i : i + 4])) for i in (0, 4))


def intervention(values, winners, reference, original, x, y):
    correct = [z > 0 for z in aligned(values)]
    answers = (x, y, y, x, y, x, x, y)
    right = [w == z for w, z in zip(winners, answers, strict=True)]
    require(both(right) <= both(correct), "ranking contradicts odds")
    require(
        all(
            (w != x or a > 0) and (w != y or a < 0)
            for w, a in zip(winners, values, strict=True)
        ),
        "winner sign",
    )
    return dict(
        four=both(correct),
        top=both(right),
        hits=sum(right),
        flipped=sum(v * r < 0 for v, r in zip(values, reference, strict=True)),
        changed=sum(w != r for w, r in zip(winners, original, strict=True)),
        ties=sum(v == 0 for v in values),
        top_ties=sum(w == -1 for w in winners),
        constant=int(max(values) < 0 or min(values) > 0),
    )


def numeric(row, panel):
    out = {}
    for t in pairs.STATES:
        field = t + "_top"
        out[field] = int(row[field])
        require(-1 <= out[field] < 50304, "winner")
    for t in pairs.PARTS:
        require((row[t + "_lo"] != "") == (panel == "pair4"), "individual swaps")
    for name in (*[k + "_lo" for k in (*pairs.STATES, *pairs.PARTS)], "G_js"):
        if row[name] != "":
            v = float(row[name])
            require(math.isfinite(v), "finite")
            out[name] = v
    require(0 <= out["G_js"] <= math.log(2) + 1e-12, "JS")
    return out


def describe(panel, layer, keys, x, y, rows, i):
    # Hold the order fixed and compare both assignments in a single row.
    k, _, tag = keys[0][0][:3]
    _, _, probe, first, _ = tag.split("_")
    a = dict(panel=panel, block=layer, k=k, probe=probe, first=first, o=1 - 2 * i)
    starts = [10 * (i + offset) for offset in (0, 4, 2, 6)]

    def eight(field, offset=0):
        at = (0, 1) if offset == 0 else (1 + offset, 5 + offset)
        return [rows[n + p][field] for n in starts for p in at]

    a["JS"] = mean(rows[n + p]["G_js"] for n in starts for p in (0, 1))
    a["D_JS"] = mean(rows[n + p]["G_js"] for n in starts for p in range(2, 10))
    ref = eight("clean_lo")
    orig = eight("clean_top")
    js = {}
    for t in (*pairs.STATES, *(pairs.PARTS if panel == "pair4" else ())):
        values = eight(t + "_lo")
        s, b, rev = response(values)
        d = [response(eight(t + "_lo", j)) for j in range(1, 5)]
        ctrl = mean(v[0] for v in d)
        js[t] = s - ctrl
        a[f"J_{t}"] = js[t]
        if t != "clean":
            a[f"E_{t}"] = (js["clean"] - js[t]) / 2
        if t in pairs.STATES:
            stats = intervention(values, eight(t + "_top"), ref, orig, x, y)
            stats.update(s=s, D=ctrl, B=b, reverse=rev, sham_B=sum(v[1] for v in d))
            a.update({name + "_" + t: z for name, z in stats.items()})
    for t in pairs.PARTS:
        a.setdefault("J_" + t, "")
        a.setdefault("E_" + t, "")
    phi = shapley(js)
    require(abs(sum(phi.values()) - js["clean"]) < 1e-10, "allocation")
    a.update({"phi_" + r: v for r, v in phi.items()})
    return a


def read(folder):
    meta = metadata(folder)
    a, b = gap.manifest(), spans.manifest()
    require(pairs.coverage(a, b) == pairs.INPUTS, "input hash")
    expected = {"control_checks": set(), "direct_checks": set()}
    reader = csv.reader(lines(folder, meta))
    require(tuple(next(reader)) == pairs.HEADER, "header")
    data = []
    for panel, x, y, keys in pairs.batches(a, b):
        k, kind, arm = keys[0][0][:3]
        ident = (k, kind, arm, panel)
        control = panel == "before"
        expected["control_checks"].add((*ident, "prior_G" if control else "all"))
        if (
            k in (0, 43)
            and arm.endswith("_p_p")
            and arm.split("_")[2] in ("0", "mixed")
        ):
            expected["direct_checks"].add((*ident, "clean"))
            if not control:
                expected["direct_checks"].add((*ident, "G"))
        if control:
            continue
        baseline = None
        for layer in pairs.LAYERS:
            rows = []
            for key, _ in keys:
                raw = next(reader, None)
                require(
                    raw is not None and raw[:8] == list(map(str, (*key, panel, layer))),
                    "row order",
                )
                rows.append(numeric(dict(zip(pairs.HEADER, raw, strict=True)), panel))
            ref = [(r["clean_lo"], r["clean_top"]) for r in rows]
            require(baseline is None or baseline == ref, "changing baseline")
            baseline = ref
            for i in (0, 1):
                data.append(describe(panel, layer, keys, x, y, rows, i))
    require(next(reader, None) is None and len(data) == 5280, "readout count")
    check_records(meta, expected)
    return data


def interval(values, draws):
    n = len(values)
    require(n in (22, 44) and len(draws) == NBOOT, "resampling")
    samples = sorted(math.fsum(values[i] for i in d) / n for d in draws)
    loo = [mean(values[:i] + values[i + 1 :]) for i in range(n)]
    return dict(
        n=n,
        estimate=mean(values),
        low=samples[499],
        high=samples[19499],
        positive=sum(v > 0 for v in values),
        loo_min=min(loo),
        loo_max=max(loo),
    )


def draws(n):
    rng = random.Random(2223)
    return [rng.choices(range(n), k=n) for _ in range(NBOOT)]


def decide(primary):
    require(set(primary) == {"fragment", "ascii"}, "primary panels")
    failed = [k for k, s in primary.items() if s["low"] <= 0]
    return dict(
        block=3, metric="E_G", support=not failed, failed=failed, panels=primary
    )


def subset(g):
    fixed = [r for r in g if r["constant_clean"] and r["B_clean"]]
    return dict(
        fixed=len(fixed),
        fixed_B_G=sum(r["B_G"] for r in fixed),
        fixed_constant_G=sum(r["constant_G"] for r in fixed),
        fixed_identical_G=sum(r["flipped_G"] == r["ties_G"] == 0 for r in fixed),
        fixed_flipped_G=sum(r["flipped_G"] for r in fixed),
        fixed_top_changed_G=sum(r["changed_G"] for r in fixed),
    )


def summarize(data):
    groups = defaultdict(list)
    for r in data:
        groups[r["panel"], r["block"], r["k"]].append(r)
    totals, units, estimates = [], [], []
    primary = {}
    indices = {n: draws(n) for n in (22, 44)}
    for panel in pairs.PANELS:
        step = 2 if panel.startswith("pair") else 1
        for layer in pairs.LAYERS:
            fs = [groups.pop((panel, layer, k)) for k in range(44)]
            require(all(len(f) == 8 // step for f in fs), "frame count")
            g = [r for f in fs for r in f]
            ident = dict(panel=panel, block=layer)
            total = dict(**ident, pairs=len(g), cells=2 * len(g), queries=8 * len(g))
            metrics = []
            for name in g[0]:
                if name in ("panel", "block", "k", "probe", "o", "first"):
                    continue
                if g[0][name] == "":
                    total[name] = ""
                elif name.startswith(("s_", "D_", "J_", "E_", "phi_")) or name == "JS":
                    total[name] = mean(r[name] for r in g)
                    if name.startswith(("J_", "E_", "phi_")):
                        metrics.append(name)
                else:
                    total[name] = sum(r[name] for r in g)
            total.update(subset(g))
            totals.append(total)
            unit = []
            for k in range(0, 44, step):
                group = [r for f in fs[k : k + step] for r in f]
                item = dict(
                    **ident, unit=k // step, start=k, stop_inclusive=k + step - 1
                )
                item.update({name: mean(r[name] for r in group) for name in metrics})
                for t in pairs.PARTS:
                    item.setdefault("J_" + t, "")
                    item.setdefault("E_" + t, "")
                unit.append(item)
            units.extend(unit)
            for name in metrics:
                info = interval([r[name] for r in unit], indices[len(unit)])
                estimates.append(dict(**ident, metric=name, **info))
                if step == 1 and layer == 3 and name == "E_G":
                    primary[panel] = info
    require(not groups, "extra cells")
    return totals, units, estimates, decide(primary)


def evaluate(folder, out):
    data = read(folder)
    totals, units, estimates, decision = summarize(data)
    out.mkdir(parents=True, exist_ok=False)
    for key, rows in (
        ("pairs", data),
        ("summaries", totals),
        ("units", units),
        ("effects", estimates),
    ):
        score.save(out / (key + ".csv"), rows)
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
