"""LRC-00-B analysis: the word and function judgements, their cross table and the verdicts.

Standard library only, Python 3.12. Run in a run directory after solo.py and context.py:

    python analyze.py explore     # rehearsal on the LRC-00 pairs
    python analyze.py confirm     # the confirmation tables, analysed once

Follows protocol.md section by section. The primary analysis uses the difference rule. The
same procedure is repeated under the both-ends rule as the secondary analysis.
"""

import csv
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate
from gate import MOVES, OFF, ON, effect, load, med

CONTROL = {"pc1": "flip", "rest": "donor"}
ENDS = ["A", "B"]
RULES = {"eligible": "difference rule", "both_ends": "both-ends rule"}
TARGET = ON["C"] + ON["K"]
REASONS = [
    "too few valid families",
    "out of range",
    "not apart from the control",
    "boundary",
    "families disagree",
    "non-specific",
]
WORDS = ["same, near", "same, not near", "different", "close call"]
COVARIATES = ["log d_norm", "ratio", "js_ab", "entropy_a", "entropy_b"]
TOLERANCE = 1e-9


def status(end, e, control):
    """Where one family's value stands against endpoint A or B."""
    if e < -0.2:
        return "reverse"
    if e > 1.2:
        return "overshoot"
    apart = e - control >= 0.2
    if end == "A":
        if e <= 0.2:
            return "agree"
        if e >= 0.3:
            return "differ" if apart else "control"
        return "boundary"
    if e <= 0.7:
        return "differ"
    if e >= 0.8:
        return "agree" if apart else "control"
    return "boundary"


def task_label(statuses):
    """One task and one endpoint: the label every valid family shares, or why there is none."""
    if len(statuses) < 2:
        return "undecided", REASONS[0]
    kinds = set(statuses)
    if kinds == {"agree"} or kinds == {"differ"}:
        return statuses[0], ""
    if kinds & {"reverse", "overshoot"}:
        return "undecided", REASONS[1]
    if "control" in kinds:
        return "undecided", REASONS[2]
    if "boundary" in kinds:
        return "undecided", REASONS[3]
    return "undecided", REASONS[4]


def combine(labels):
    """The labels of the judged tasks into the function judgement for one endpoint."""
    if not labels:
        return "undecided", ""
    if len(labels) == 1:
        return labels[0], "single task"
    if "differ" in labels:
        return "differ", "split across tasks" if "agree" in labels else ""
    if set(labels) == {"agree"}:
        return "agree", ""
    return "undecided", ""


def word(end, low, high):
    """The word judgement against one endpoint from the FP32 and FP64 solo rows."""
    z = end.lower()
    same = [r["top"] == r["top_" + z] for r in (low, high)]
    if all(same):
        kind = "same"
    elif not any(same) and float(high["margin_" + z]) >= 0.1:
        kind = "different"
    else:
        kind = "close call"
    near = float(high["js_" + z]) <= 0.1 * float(high["js_ab"])
    return kind, near


def binomial_cdf(k, n, p):
    """P(X <= k) for X ~ Binomial(n, p), 0 < p < 1."""
    terms = (
        math.lgamma(n + 1)
        - math.lgamma(i + 1)
        - math.lgamma(n - i + 1)
        + i * math.log(p)
        + (n - i) * math.log1p(-p)
        for i in range(k + 1)
    )
    return min(1.0, math.fsum(math.exp(x) for x in terms))


def clopper_pearson(k, n, level=0.95):
    """Exact two-sided interval for a binomial proportion."""
    if n == 0:
        return 0.0, 1.0
    alpha = (1 - level) / 2

    def root(f):  # f decreases in p and changes sign inside (0, 1)
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        return (lo + hi) / 2

    lower = 0.0 if k == 0 else root(lambda p: alpha - (1 - binomial_cdf(k - 1, n, p)))
    upper = 1.0 if k == n else root(lambda p: binomial_cdf(k, n, p) - alpha)
    return lower, upper


def match(treated, controls, z):
    """One-to-one matching in ascending pair order: the nearest unused control inside 1 SD."""
    free, matched = set(controls), []
    for p in sorted(treated):
        best = None
        for c in sorted(free):
            gap = [abs(x - y) for x, y in zip(z[p], z[c])]
            if max(gap) <= 1:
                distance = math.fsum(g * g for g in gap)
                if best is None or distance < best[0]:
                    best = (distance, c)
        if best:
            matched.append((p, best[1]))
            free.remove(best[1])
    return matched


def bootstrap(values, draws=10000, seed=99000):
    """The 5th and 95th percentile of the median over resamples of the matched pairs."""
    rng = random.Random(seed)
    n = len(values)
    medians = sorted(
        median(values[rng.randrange(n)] for _ in range(n)) for _ in range(draws)
    )
    return medians[draws // 20], medians[draws - draws // 20 - 1]


def verdict(withheld, candidates, cases):
    if withheld:
        return "withheld: " + "; ".join(withheld)
    if candidates < 20:
        return f"withheld: {candidates} candidates, fewer than 20"
    if cases >= 10:
        return "observed"
    upper = clopper_pearson(cases, candidates)[1]
    return f"not observed; 95% upper bound on the proportion {upper:.3f}"


def analyse(rows, solo, rule):
    """Everything the protocol judges, under one eligibility rule."""
    good = [r for r in rows if r["valid"]]
    cell = defaultdict(list)
    for r in good:
        cell[r["family"], r["pair"]].append(r)
    pairs = sorted({r["pair"] for r in rows})
    tokens = {r["pair"]: (r["a"], r["b"]) for r in rows}
    if rule == "eligible":
        wide = lambda r: r["sep"] >= 2
    else:
        wide = lambda r: r["lo_A"] >= 1 and r["lo_B"] <= -1

    # The whole experiment: conditions 1 and 3 remove families, then tasks.
    families, kept = [], {}
    for task, names in ON.items():
        kept[task] = []
        for family in names:
            group = [r for r in good if r["family"] == family]
            ratios = [r["s"] / r["sep"] for r in group if wide(r)]
            mu = median(ratios) if ratios else None
            count = sum(r[rule] for r in group)
            ok, note = gate.judge(task, count, len(group), mu)
            families.append(
                dict(family=family, frames=len(group), eligible=count, mu=mu, note=note)
            )
            if ok:
                kept[task].append(family)
    tasks = [task for task in ON if len(kept[task]) >= 2]

    # Each transplant: family values, task labels, the off-target check, the function.
    units, values = [], {}
    for pair in pairs:
        value, pooled = {}, []
        for task in tasks:
            for family in kept[task]:
                ok = [r for r in cell[family, pair] if r[rule]]
                if len(ok) >= 5:
                    value[family] = dict(
                        {m: median(effect(r, m) for r in ok) for m in MOVES},
                        frames=len(ok),
                        **{
                            "nat_" + m: median(r["lo_A"] - r["lo_" + m] for r in ok)
                            for m in CONTROL
                        },
                    )
                    pooled += ok
        values[pair] = value
        off = [r for family in OFF for r in cell[family, pair] if r["usable"]]
        for component, control in CONTROL.items():
            u = dict(pair=pair, component=component, frames=len(pooled), off_frames=len(off))
            shift = "lo_" + component
            u["moved"] = median(abs(r["lo_A"] - r[shift]) for r in pooled) if pooled else None
            u["off"] = median(abs(r[shift] - r["lo_A"]) for r in off) if off else None
            u["share"] = median(r["ratio_c"] for r in pooled) if pooled else None
            label = {
                (end, task): task_label(
                    [
                        status(end, value[f][component], value[f][control])
                        for f in kept[task]
                        if f in value
                    ]
                )
                for end in ENDS
                for task in tasks
            }
            sensitive = [
                key
                for key, (name, _) in label.items()
                if (key[0], name) in {("A", "differ"), ("B", "agree")}
            ]
            u["sensitive"] = bool(sensitive)
            u["nonspecific"] = bool(sensitive) and (
                len(off) < 8 or u["off"] >= u["moved"] / 2
            )
            if u["nonspecific"]:
                for key in sensitive:
                    label[key] = ("undecided", REASONS[5])
            u["label"] = label
            u["function"] = {
                end: combine([label[end, task][0] for task in tasks]) for end in ENDS
            }
            u["word"] = {
                end: word(end, solo[32, pair, component], solo[64, pair, component])
                for end in ENDS
            }
            units.append(u)

    # Condition 5 for the whole experiment, then the two hypotheses.
    withheld = [] if tasks else ["no task keeps two families (conditions 1 to 3)"]
    specific = {}
    for component in CONTROL:
        had = [u for u in units if u["component"] == component and u["sensitive"]]
        lost = sum(u["nonspecific"] for u in had)
        specific[component] = (lost, len(had))
        if 2 * lost > len(had):
            withheld.append(
                f"condition 5: {lost} of {len(had)} {component} transplants are non-specific"
            )
    for u in units:
        u["h1"], u["h2"] = {}, {}
        for end in ENDS:
            kind, near = u["word"][end]
            decided = u["function"][end][0]
            # Share of the squared distance that this component moved inside the contexts.
            moved = u["share"]
            if moved is not None and u["component"] == "rest":
                moved = 1 - moved
            if kind == "close call":
                u["h1"][end] = u["h2"][end] = "word close call"
                continue
            if kind == "different":
                u["h2"][end] = ""
                if decided == "undecided":
                    u["h1"][end] = "function undecided"
                elif end == "A" and not moved > 0.5:
                    u["h1"][end] = "small move"
                else:
                    u["h1"][end] = "case" if decided == "agree" else "candidate"
            else:
                u["h1"][end] = ""
                if not near:
                    u["h2"][end] = "word same, not near"
                elif decided == "undecided":
                    u["h2"][end] = "function undecided"
                else:
                    u["h2"][end] = "case" if decided == "differ" else "candidate"
    result = dict(
        rule=rule,
        families=families,
        kept=kept,
        tasks=tasks,
        units=units,
        values=values,
        tokens=tokens,
        specific=specific,
        withheld=withheld,
        verdict={},
    )
    for name in ("h1", "h2"):
        tags = Counter(u[name][end] for u in units for end in ENDS)
        result["verdict"][name] = verdict(
            withheld, tags["case"] + tags["candidate"], tags["case"]
        )
    return result


def compare(result, solo):
    """Word-differs against word-same transplants, matched on five solo covariates."""
    pairs = sorted(result["values"])
    raw = {}
    for p in pairs:
        r = solo[64, p, "pc1"]
        raw[p] = [math.log(float(r["d_norm"]))] + [float(r[k]) for k in COVARIATES[1:]]
    centre = [mean(raw[p][i] for p in pairs) for i in range(5)]
    scale = [stdev(raw[p][i] for p in pairs) for i in range(5)]
    # A covariate that does not vary puts every pair at the same place.
    z = {
        p: [(x - c) / s if s else 0.0 for x, c, s in zip(raw[p], centre, scale)]
        for p in pairs
    }
    out = []
    for component in CONTROL:
        units = {u["pair"]: u for u in result["units"] if u["component"] == component}
        for end in ENDS:
            for task in result["tasks"]:
                value = {}
                for p in pairs:
                    family = [
                        result["values"][p][f][component]
                        for f in result["kept"][task]
                        if f in result["values"][p]
                    ]
                    if len(family) >= 2:
                        value[p] = median(family)
                treated = [p for p in value if units[p]["word"][end][0] == "different"]
                controls = [p for p in value if units[p]["word"][end][0] == "same"]
                matched = match(treated, controls, z)
                gaps = [value[p] - value[c] for p, c in matched]
                row = dict(
                    component=component,
                    end=end,
                    task=task,
                    treated=len(treated),
                    controls=len(controls),
                    matched=len(matched),
                    statement="not judged: fewer than 10 matched pairs",
                )
                if gaps:
                    row["median"] = median(gaps)
                    row["low"], row["high"] = bootstrap(gaps)
                if len(gaps) >= 10:
                    inside = -0.15 <= row["low"] and row["high"] <= 0.15
                    row["statement"] = (
                        "a change of top token does not change the function effect"
                        if inside
                        else "interval not inside +-0.15"
                    )
                out.append(row)
    return out


def report(result, solo):
    rule, units = result["rule"], result["units"]
    print(f"\n{'=' * 12} {RULES[rule]} {'=' * 12}")
    print("whole experiment, conditions 1 and 3")
    print("family  pair-frames  eligible   rate  med mu")
    for f in result["families"]:
        print(
            f"{f['family']:6}  {f['frames']:11}  {f['eligible']:8}  "
            f"{f['eligible'] / max(f['frames'], 1):.3f}  "
            f"{'n/a' if f['mu'] is None else round(f['mu'], 3):6}{f['note']}"
        )
    for task in ON:
        print(f"task {task}: kept {', '.join(result['kept'][task]) or 'none'}")
    judged = result["tasks"]
    mode = {0: "none", 1: f"single task ({judged[0]})" if judged else "", 2: "both tasks"}
    print(f"tasks judged: {mode[len(judged)]}")
    count = Counter(len(v) for v in result["values"].values())
    print(
        "valid families per pair: "
        + ", ".join(f"{k} families {count[k]} pairs" for k in sorted(count))
    )

    print("\neffect vectors: family values over the pairs where the family is valid")
    print("comp  family  pairs  median e  median control e  median effect in nats")
    for component, control in CONTROL.items():
        for family in TARGET:
            got = [v[family] for v in result["values"].values() if family in v]
            print(
                f"{component:4}  {family:6}  {len(got):5}  {med(v[component] for v in got):8}  "
                f"{med(v[control] for v in got):16}  "
                f"{med(v['nat_' + component] for v in got)}"
            )
    print("on-target and off-target movement in nats, median over pairs of the pair's median")
    for component in CONTROL:
        mine = [u for u in units if u["component"] == component]
        print(
            f"{component:4}  on-target {med(u['moved'] for u in mine if u['moved'] is not None)}  "
            f"off-target {med(u['off'] for u in mine if u['off'] is not None)}  "
            f"pairs with fewer than 8 usable off-target frames "
            f"{sum(u['off_frames'] < 8 for u in mine)}"
        )

    print("\ntask labels, one row per component, endpoint and task")
    print("comp  end  task  agree  differ  undecided  " + "  ".join(REASONS))
    for component in CONTROL:
        for end in ENDS:
            for task in judged:
                labels = [u["label"][end, task] for u in units if u["component"] == component]
                names = Counter(name for name, _ in labels)
                why = Counter(reason for _, reason in labels)
                print(
                    f"{component:4}  {end:3}  {task:4}  {names['agree']:5}  {names['differ']:6}  "
                    f"{names['undecided']:9}  "
                    + "  ".join(f"{why[r]:{len(r)}}" for r in REASONS)
                )
    print("\ncondition 5, transplants with an 'A differ' or 'B agree' task label")
    for component, (lost, had) in result["specific"].items():
        print(f"{component:4}  with such a label {had}  made non-specific {lost}")

    print("\nword x function, one unit per pair, component and endpoint")
    print("comp  end  word            agree  differ  undecided")
    for component in CONTROL:
        for end in ENDS:
            cells = Counter()
            for u in units:
                if u["component"] == component:
                    kind, near = u["word"][end]
                    if kind == "same":
                        kind = "same, near" if near else "same, not near"
                    cells[kind, u["function"][end][0]] += 1
            for kind in WORDS:
                print(
                    f"{component:4}  {end:3}  {kind:14}  {cells[kind, 'agree']:5}  "
                    f"{cells[kind, 'differ']:6}  {cells[kind, 'undecided']:9}"
                )
    notes = Counter(u["function"][end][1] for u in units for end in ENDS)
    print(f"function notes: split across tasks {notes['split across tasks']}")

    for name, title, out in [
        ("h1", "hypothesis 1: the word differs from Z and the function agrees with Z", "small move"),
        ("h2", "hypothesis 2: the word is the same and near Z and the function differs", "word same, not near"),
    ]:
        print(f"\n{title}")
        print(f"comp  end  candidates  cases  95% interval    function undecided  {out}  word close call")
        total = Counter()
        for component in CONTROL:
            for end in ENDS:
                tags = Counter(u[name][end] for u in units if u["component"] == component)
                n, k = tags["case"] + tags["candidate"], tags["case"]
                total += Counter(candidates=n, cases=k)
                total[end] += k
                lo, hi = clopper_pearson(k, n)
                print(
                    f"{component:4}  {end:3}  {n:10}  {k:5}  {lo:.3f}..{hi:.3f}    "
                    f"{tags['function undecided']:18}  {tags[out]:{len(out)}}  "
                    f"{tags['word close call']:15}"
                )
        split = f" (endpoint A {total['A']}, endpoint B {total['B']})" if name == "h1" else ""
        print(f"total: candidates {total['candidates']}, cases {total['cases']}{split}")
        print(f"verdict: {result['verdict'][name]}")
    both = sum(u["h2"]["A"] == "case" and u["h1"]["B"] == "case" for u in units)
    print(f"\ntransplants counted for hypothesis 2 at A and hypothesis 1 at B: {both}")

    print("\nword differs against word same, matched (descriptive)")
    print("comp  end  task  treated  controls  matched  unmatched  median   5%..95%          statement")
    for row in compare(result, solo):
        interval = f"{row['low']:.3f}..{row['high']:.3f}" if "low" in row else "n/a"
        print(
            f"{row['component']:4}  {row['end']:3}  {row['task']:4}  {row['treated']:7}  "
            f"{row['controls']:8}  {row['matched']:7}  {row['treated'] - row['matched']:9}  "
            f"{format(row['median'], '.3f') if 'median' in row else 'n/a':>6}   {interval:15}  "
            f"{row['statement']}"
        )

    print("\npc1 against rand, family value of pc1 minus that of rand (descriptive)")
    for family in TARGET:
        gaps = [v[family]["pc1"] - v[family]["rand"] for v in result["values"].values() if family in v]
        print(f"{family:6}  pairs {len(gaps):4}  median {med(gaps)}")


def table(results, stage):
    """One row per rule, pair and component: the effect vector, labels and judgements."""
    fields = ["rule", "pair", "a", "b", "component", "frames", "moved", "off", "off_frames"]
    fields += ["share_c", "nonspecific"]
    fields += [f"{kind}_{f}" for f in TARGET for kind in ("e", "control", "nat", "frames")]
    fields += [f"label_{end}_{task}" for end in ENDS for task in ON]
    fields += [f"{name}_{end}" for end in ENDS for name in ("function", "note", "word", "near", "h1", "h2")]
    with Path(f"data/{stage}_transplants.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fields, restval="")
        writer.writeheader()
        for result in results:
            for u in result["units"]:
                a, b = result["tokens"][u["pair"]]
                row = dict(
                    rule=result["rule"],
                    pair=u["pair"],
                    a=a,
                    b=b,
                    component=u["component"],
                    frames=u["frames"],
                    moved=u["moved"],
                    off=u["off"],
                    off_frames=u["off_frames"],
                    share_c=u["share"],
                    nonspecific=int(u["nonspecific"]),
                )
                for family, v in result["values"][u["pair"]].items():
                    row["e_" + family] = v[u["component"]]
                    row["control_" + family] = v[CONTROL[u["component"]]]
                    row["nat_" + family] = v["nat_" + u["component"]]
                    row["frames_" + family] = v["frames"]
                for (end, task), (name, reason) in u["label"].items():
                    row[f"label_{end}_{task}"] = name + (f": {reason}" if reason else "")
                for end in ENDS:
                    row["function_" + end], row["note_" + end] = u["function"][end]
                    row["word_" + end], near = u["word"][end]
                    row["near_" + end] = int(near)
                    row["h1_" + end], row["h2_" + end] = u["h1"][end], u["h2"][end]
                writer.writerow({k: ("" if v is None else v) for k, v in row.items()})


def solo_table(stage, rows):
    """The solo rows by precision, pair and component, after checking the panel."""
    table = {}
    raw = load(f"data/{stage}_solo.csv")
    for r in raw:
        table[int(r["precision"]), int(r["pair"]), r["mode"]] = r
    tokens = {r["pair"]: (r["a"], r["b"]) for r in rows}
    if len(table) != len(raw) or set(table) != {
        (precision, pair, mode)
        for precision in (32, 64)
        for pair in tokens
        for mode in CONTROL
    }:
        raise SystemExit("incomplete solo panel")
    if any((r["a"], r["b"]) != tokens[key[1]] for key, r in table.items()):
        raise SystemExit("the solo and context stages used different pairs")
    return table


def archive(solo):
    """The solo stage against the endpoints LRC-00 archived for the same pairs."""
    for precision, name in ((64, "double"), (32, "swap")):
        worst, tops, seen = 0.0, 0, 0
        for old in load(f"lrc00/{name}.csv"):
            key = (precision, int(old["pair"]), old["mode"])
            if old["condition"] == "solo" and float(old["t"]) == 1 and key in solo:
                new = solo[key]
                if (new["a"], new["b"]) != (old["a"], old["b"]):
                    raise SystemExit("the solo stage and the archive use different pairs")
                seen += 1
                tops += any(new[k] != old[k] for k in ("top", "top_a", "top_b"))
                worst = max(
                    [worst]
                    + [abs(float(new[k]) - float(old[k])) for k in ("js_a", "js_b", "js_ab", "ratio")]
                )
        print(
            f"against lrc00/{name}.csv (FP{precision}): rows {seen}  "
            f"rows with a different top-1 {tops}  largest difference in JS or ratio {worst:.1e}"
        )
        if 2 * seen != len(solo) or (precision == 64 and tops):
            raise SystemExit("the solo stage does not reproduce the archived endpoints")


def main():
    stage = sys.argv[1]
    meta = json.loads(Path(f"data/{stage}_meta.json").read_text())
    rows = gate.frames(stage, meta)
    if any(
        not math.isfinite(x) for r in rows for k, x in r.items() if k.startswith("lo_")
    ):
        raise SystemExit("a log-odds is not finite")
    solo = solo_table(stage, rows)
    if stage == "confirm":
        listed = {int(r["pair"]): (r["a"], r["b"]) for r in load("confirm_ids.csv")}
        if listed != {r["pair"]: (r["a"], r["b"]) for r in rows}:
            raise SystemExit("the tables do not hold the committed confirmation pairs")
    print(f"LRC-00-B {stage} analysis")
    if stage != "confirm":
        print("a rehearsal on the exploration set: an implementation check, not a result")
    gate.describe(stage, meta, rows)

    checks = load(f"data/{stage}_solo_checks.csv")
    worst = {
        precision: max(float(c["reverse_max_abs"]) for c in checks if c["precision"] == precision)
        for precision in ("32", "64")
    }
    solo_meta = json.loads(Path(f"data/{stage}_solo_meta.json").read_text())
    print("\nsolo stage")
    print(
        f"commit {solo_meta['commit']}  dirty files {solo_meta['dirty_files']}  "
        f"threads {solo_meta['threads']}  axis explained FP32 "
        f"{solo_meta['axis_explained_fp32']:.4f}  FP64 {solo_meta['axis_explained_fp64']:.4f}"
    )
    if stage != "confirm":
        archive(solo)
    print(f"full-swap check, largest probability difference: FP32 {worst['32']:.2e}  FP64 {worst['64']:.2e}")
    if worst["64"] > TOLERANCE:
        raise SystemExit("the FP64 solo check failed: rerun the stage and record why")
    for component in CONTROL:
        keys = [key for key in solo if key[0] == 64 and key[2] == component]
        changed = Counter(
            col
            for _, pair, _ in keys
            for col in ("top", "top_a", "top_b")
            if solo[32, pair, component][col] != solo[64, pair, component][col]
        )
        print(
            f"{component:4}  pairs {len(keys)}  top-1 differs between FP32 and FP64: "
            f"moved point {changed['top']}, A {changed['top_a']}, B {changed['top_b']}"
        )

    results = [analyse(rows, solo, rule) for rule in RULES]
    for result in results:
        report(result, solo)
    table(results, stage)
    print("\nconclusions")
    for result in results:
        for name in ("h1", "h2"):
            print(f"{RULES[result['rule']]:15}  hypothesis {name[1]}: {result['verdict'][name]}")
    print("the primary analysis is the difference rule; the both-ends rule is reported with it")


if __name__ == "__main__":
    main()
