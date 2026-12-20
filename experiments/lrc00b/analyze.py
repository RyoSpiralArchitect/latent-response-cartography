"""LRC-00-B analysis: the word and function judgements, their cross table and the verdicts.

Standard library only, Python 3.12. Run in a run directory after solo.py and context.py:

    python analyze.py explore     # rehearsal on the LRC-00 pairs
    python analyze.py confirm     # the confirmation tables, analysed once

Follows protocol.md section by section. The primary analysis uses the difference rule. The
same procedure is repeated under the both-ends rule as the secondary analysis.

The confirmation tables are analysed once. A correction of an implementation error runs on
the saved tables with LRC00B_REANALYSIS set to its reason: it writes to a new directory
reanalysis-<k> and leaves the first analysis as it is (protocol.md, step 5).
"""

import contextlib
import csv
import io
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median, stdev

sys.path.insert(0, str(Path(__file__).resolve().parent))
import freeze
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
WORDS = ["same", "different", "close call"]
COVARIATES = ["log d_norm", "ratio", "js_ab", "entropy_a", "entropy_b"]
SOLO_VALUES = ["js_a", "js_b", "js_ab", "margin_a", "margin_b", "d_norm", "ratio", "entropy_a", "entropy_b"]
SOLO_SHARED = ["ratio", "d_norm", "js_ab", "entropy_a", "entropy_b", "top_a", "top_b"]
JUDGED = ["function", "note", "word", "near", "h1", "h2"]
SLACK = 1e-6  # rounding allowed at the ends of a physical range
# The solo table holds both precisions. In FP32 the probabilities over the 50,304 tokens sum
# to 1 only to a few 1e-6, and a JS near ln 2 inherits that: confirmation attempt 1 stopped
# on FP32 values 2.4e-6 above ln 2. The FP32 values serve the top-1 comparison only.
ROUNDING = {64: SLACK, 32: 1e-4}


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


def verdict(withheld, candidates, cases, tasks=("C", "K")):
    """The conclusion for one hypothesis. A judgement on one task alone says so."""
    scope = f" (single task: {tasks[0]})" if len(tasks) == 1 else ""
    if withheld:
        return "withheld: " + "; ".join(withheld) + scope
    if candidates < 20:
        return f"withheld: {candidates} candidates, fewer than 20{scope}"
    if cases >= 10:
        return "observed" + scope
    upper = clopper_pearson(cases, candidates)[1]
    return f"not observed; 95% upper bound on the proportion {upper:.3f}{scope}"


def analyse(rows, solo, rule, pool="surviving"):
    """Everything the protocol judges, under one eligibility rule.

    pool="judged" takes a transplant's valid families from the judged tasks only, as the
    code did before protocol v0.7. It is kept to show what that correction changes.
    """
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
    # A family that survives stays a candidate for "valid family" in every transplant, also
    # when its task is withheld. Labels are given only for the tasks that are judged.
    alive = [
        family
        for task in ON
        if pool == "surviving" or task in tasks
        for family in kept[task]
    ]

    # Each transplant: family values, task labels, the off-target check, the function.
    units, values = [], {}
    for pair in pairs:
        value, pooled = {}, []
        for family in alive:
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
            # Did this component move more than half of the squared distance in context?
            u["big"] = None
            if pooled:
                u["big"] = u["share"] > 0.5 if component == "pc1" else u["share"] < 0.5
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
    # A unit that is not a candidate gets one reason, in this order: the word is a close
    # call; the word is the same but not near (hypothesis 2); the function is undecided;
    # the move is small (hypothesis 1 at A).
    for u in units:
        u["h1"], u["h2"] = {}, {}
        for end in ENDS:
            kind, near = u["word"][end]
            decided = u["function"][end][0]
            if kind == "close call":
                u["h1"][end] = u["h2"][end] = "word close call"
            elif kind == "different":
                u["h2"][end] = ""
                if decided == "undecided":
                    u["h1"][end] = "function undecided"
                elif end == "A" and not u["big"]:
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
        pool=pool,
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
            withheld, tags["case"] + tags["candidate"], tags["case"], tasks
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
                        "interval inside +-0.15" if inside else "interval not inside +-0.15"
                    )
                out.append(row)
    return out


def report(result, comparisons, other=None):
    """Print one rule's analysis. other is the same analysis with the pooling of v0.6."""
    rule, units = result["rule"], result["units"]
    print(f"\n{'=' * 12} {RULES[rule]} {'=' * 12}")
    print("whole experiment, conditions 1 and 3")
    print("family  pair-frames  eligible   rate  med mu")
    for f in result["families"]:
        rate = f"{f['eligible'] / f['frames']:.3f}" if f["frames"] else "  n/a"
        print(
            f"{f['family']:6}  {f['frames']:11}  {f['eligible']:8}  {rate}  "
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
    print(
        "comp  family  pairs  median e  median control e  median effect in nats  "
        "reverse (e < -0.2)  overshoot (e > 1.2)"
    )
    for component, control in CONTROL.items():
        for family in TARGET:
            got = [v[family] for v in result["values"].values() if family in v]
            print(
                f"{component:4}  {family:6}  {len(got):5}  {med(v[component] for v in got):8}  "
                f"{med(v[control] for v in got):16}  "
                f"{med(v['nat_' + component] for v in got):21}  "
                f"{sum(v[component] < -0.2 for v in got):18}  "
                f"{sum(v[component] > 1.2 for v in got):19}"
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
    print("comp  end  word        near  agree  differ  undecided")
    for component in CONTROL:
        for end in ENDS:
            cells = Counter(
                (*u["word"][end], u["function"][end][0])
                for u in units
                if u["component"] == component
            )
            for kind in WORDS:
                for near in (True, False):
                    print(
                        f"{component:4}  {end:3}  {kind:10}  {'yes' if near else 'no':4}  "
                        f"{cells[kind, near, 'agree']:5}  {cells[kind, near, 'differ']:6}  "
                        f"{cells[kind, near, 'undecided']:9}"
                    )
    notes = Counter(u["function"][end][1] for u in units for end in ENDS)
    print(f"function notes: split across tasks {notes['split across tasks']}")

    for name, title, out, rest in [
        ("h1", "hypothesis 1: the word differs from Z and the function agrees with Z", "small move", "word same"),
        ("h2", "hypothesis 2: the word is the same and near Z and the function differs", "word same, not near", "word different"),
    ]:
        print(f"\n{title}")
        print(
            "each row adds up to its units: the candidates, one reason for each unit of this "
            "word class that is no candidate,"
        )
        print(
            "in the order of the protocol, and the units of the other word class. "
            "A close call is counted under both hypotheses."
        )
        print(
            f"comp  end  units  candidates  cases  95% interval    function undecided  {out}  "
            f"word close call  {rest}"
        )
        total = Counter()
        for component in CONTROL:
            for end in ENDS:
                tags = Counter(u[name][end] for u in units if u["component"] == component)
                n, k = tags["case"] + tags["candidate"], tags["case"]
                total += Counter(candidates=n, cases=k)
                total[end] += k
                interval = "{:.3f}..{:.3f}".format(*clopper_pearson(k, n)) if n else "n/a"
                print(
                    f"{component:4}  {end:3}  {sum(tags.values()):5}  {n:10}  {k:5}  {interval:12}    "
                    f"{tags['function undecided']:18}  {tags[out]:{len(out)}}  "
                    f"{tags['word close call']:15}  {tags['']:{len(rest)}}"
                )
        split = f" (endpoint A {total['A']}, endpoint B {total['B']})" if name == "h1" else ""
        print(f"total: candidates {total['candidates']}, cases {total['cases']}{split}")
        if name == "h1":
            # Whatever the function. A transplant without a valid family has no movement
            # to measure: it is neither a small move nor a large one.
            print("units whose word differs from A, by the size of the move (whatever the function)")
            for c in CONTROL:
                moves = Counter(
                    (u["big"], u["function"]["A"][0] == "undecided")
                    for u in units
                    if u["component"] == c and u["word"]["A"][0] == "different"
                )
                print(
                    f"{c:4}  units {sum(moves.values())}  "
                    f"small move {moves[False, False] + moves[False, True]} "
                    f"({moves[False, True]} of them with the function undecided)  "
                    f"large move {moves[True, False] + moves[True, True]}  "
                    f"no valid family, movement not available {moves[None, False] + moves[None, True]}"
                )
        print(f"verdict: {result['verdict'][name]}")
        if other:
            tags = Counter(u[name][end] for u in other["units"] for end in ENDS)
            print(
                "with the valid families of the judged task only (the code before protocol v0.7): "
                f"candidates {tags['case'] + tags['candidate']}, cases {tags['case']}, "
                f"verdict: {other['verdict'][name]}"
            )
    forward = {(u["pair"], u["component"]) for u in units if u["h2"]["A"] == u["h1"]["B"] == "case"}
    back = {(u["pair"], u["component"]) for u in units if u["h1"]["A"] == u["h2"]["B"] == "case"}
    print(
        f"\ntransplants that are a case of both hypotheses: hypothesis 2 at A with "
        f"hypothesis 1 at B {len(forward)}, hypothesis 1 at A with hypothesis 2 at B "
        f"{len(back)}, either {len(forward | back)}"
    )

    print("\nword differs against word same, matched (descriptive)")
    print("the interval is for the median difference of the matched pairs; it is no test of equality")
    print("comp  end  task  treated  controls  matched  unmatched  median   5%..95%          statement")
    for row in comparisons:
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


def table(results):
    """The transplant table as CSV text. One row per rule, pair and component."""
    fields = ["rule", "pair", "a", "b", "component", "frames", "moved", "off", "off_frames"]
    fields += ["share_c", "big_move", "nonspecific"]
    fields += [f"{kind}_{f}" for f in TARGET for kind in ("e", "control", "nat", "frames")]
    fields += [f"label_{end}_{task}" for end in ENDS for task in ON]
    fields += [f"{name}_{end}" for end in ENDS for name in JUDGED]
    text = io.StringIO(newline="")
    writer = csv.DictWriter(text, fields, restval="")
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
                big_move=None if u["big"] is None else int(u["big"]),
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
    return text.getvalue()


def solo_table(stage, tokens):
    """The solo rows by precision, pair and component, after checking the panel.

    Stops unless every row belongs to this stage and these pairs, every value is finite
    and inside its physical range, every top token is a canonical ID of the vocabulary and
    agrees with its margin, and the two components of a pair report the same endpoints.
    """
    table = {}
    raw = load(f"data/{stage}_solo.csv")
    for r in raw:
        table[int(r["precision"]), int(r["pair"]), r["mode"]] = r
    if len(table) != len(raw) or set(table) != {
        (precision, pair, mode)
        for precision in (32, 64)
        for pair in tokens
        for mode in CONTROL
    }:
        raise SystemExit("incomplete solo panel")
    if any((r["a"], r["b"]) != tokens[key[1]] or r["stage"] != stage for key, r in table.items()):
        raise SystemExit("the solo and context stages used different pairs")
    limits = dict(
        js_a=math.log(2), js_b=math.log(2), js_ab=math.log(2), ratio=1.0,
        entropy_a=math.log(freeze.VOCAB), entropy_b=math.log(freeze.VOCAB),
    )
    for (precision, pair, mode), r in table.items():
        x = {k: float(r[k]) for k in SOLO_VALUES}
        if not all(math.isfinite(v) for v in x.values()):
            raise SystemExit("a solo value is not finite")
        if (
            any(not -ROUNDING[precision] <= x[k] <= top + ROUNDING[precision] for k, top in limits.items())
            or x["d_norm"] <= 0
            or min(x["margin_a"], x["margin_b"]) < 0
        ):
            raise SystemExit(f"a solo value is outside its range: pair {pair}")
        for col in ("top", "top_a", "top_b"):
            if not (r[col].isascii() and r[col].isdigit() and str(int(r[col])) == r[col]) or int(r[col]) >= freeze.VOCAB:
                raise SystemExit(f"a top token is not a token ID: pair {pair}")
        if any(r["top"] == r["top_" + z] and x["margin_" + z] != 0 for z in "ab"):
            raise SystemExit(f"a top token and its margin disagree: pair {pair}")
        twin = table[precision, pair, "pc1"]
        if any(r[k] != twin[k] for k in SOLO_SHARED):
            raise SystemExit(f"the two components report different endpoints: pair {pair}")
    return table


def registered(stage, meta, solo_meta, rows):
    """Stop unless the tables are the registered panel of this stage. Returns the pairs."""
    checks = load(f"data/{stage}_checks.csv")
    seeds = {(c["family"], int(c["sample"])): int(c["seed"]) for c in checks}
    design = {
        (family, sample): freeze.FRAME_SEED[stage] + 100 * f + sample
        for f, family in enumerate(freeze.FAMILIES)
        for sample in range(freeze.SAMPLES[stage])
    }
    problems, tokens = [], {}
    if seeds != design or any(c["stage"] != stage for c in checks):
        problems.append("frames or their seeds")
    for r in rows:
        if tokens.setdefault(r["pair"], (r["a"], r["b"])) != (r["a"], r["b"]):
            problems.append(f"pair {r['pair']} changes between frames")
            break
    if sorted(tokens) != list(range(freeze.PAIRS[stage])) or len(rows) != len(design) * len(tokens):
        problems.append("pairs")
    if any("lo_D" not in r for r in rows):
        problems.append("the D run")
    # Everything the report prints from the metadata is checked here, before any output.
    for m, step, numbers in (
        (meta, "context", ["axis_explained"]),
        (solo_meta, "solo", ["axis_explained_fp32", "axis_explained_fp64"]),
    ):
        if (
            m.get("stage") != stage
            or m.get("threads") != freeze.THREADS[step]
            or m.get("pairs") != freeze.PAIRS[stage]
        ):
            problems.append(f"{step} stage, its pairs or its thread count")
        if any(not isinstance(m.get(k), str) for k in ("commit", "dirty_files", "python", "platform", "torch")):
            problems.append(f"{step} metadata")
        if any(
            not isinstance(m.get(k), float) or not 0 < m[k] <= 1 + SLACK for k in numbers
        ):
            problems.append(f"{step} axis")
    if (
        meta.get("dtype") != "torch.float64"
        or meta.get("frames") != len(design)
        or meta.get("rng_matches_archive") is not True
    ):
        problems.append("context precision, frames or sampling")
    if any(meta.get(k) != solo_meta.get(k) for k in ("python", "platform", "torch")):
        problems.append("the two stages ran in different environments")
    if stage == "confirm":
        if not (
            re.fullmatch(r"[0-9a-f]{40}", str(meta.get("commit")))
            and meta["commit"] == solo_meta.get("commit")
            and meta.get("dirty_files") == solo_meta.get("dirty_files") == "0"
        ):
            problems.append("the two stages are not from one clean commit")
        found = freeze.attempt()
        if found is None or found["commit"] != meta.get("commit"):
            problems.append("the tables are not from the commit of this attempt")
        listed = Path(freeze.REGISTERED)
        if (
            not str(meta.get("python")).startswith("3.12.")
            or not str(meta.get("platform")).startswith("Linux")
            or meta.get("machine") != "x86_64"
            or not listed.is_file()
            or f"torch=={meta.get('torch')}" not in listed.read_text().split("\n")
        ):
            problems.append("not measured in the registered environment")
        if tokens != {k: (str(a), str(b)) for k, (a, b) in enumerate(freeze.manifest())}:
            problems.append("pairs differ from the committed list")
    if problems:
        raise SystemExit("not the registered panel: " + "; ".join(problems))
    return tokens


def begin(stage):
    """Where this analysis writes, and how it is introduced. Called after every input check.

    The confirmation tables are analysed once. The first analysis leaves a mark before it
    writes or prints anything: from then on the pairs and frames are not measured again,
    whatever happens to the output. It runs the code of the recorded attempt. A later
    analysis needs LRC00B_REANALYSIS with its reason and writes to a new directory.
    """
    if stage != "confirm":
        return Path("data"), []
    reason = " ".join(os.environ.get("LRC00B_REANALYSIS", "").split())
    mark = Path("analysis.started")
    code = [f"{name} {freeze.digest(Path(__file__).resolve().parent / name)}" for name in ("analyze.py", "gate.py", "freeze.py")]
    if not reason:
        found = freeze.attempt()
        problems = freeze.intact(found) if found else ["no attempt record"]
        if not Path("done.context").is_file():
            problems.append("the context stage has not finished here")
        if problems:
            raise SystemExit("not analysed: " + "; ".join(problems))
        try:
            handle = os.open(mark, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise SystemExit(
                "These tables have been analysed. A correction of the analysis needs "
                "LRC00B_REANALYSIS with its reason: protocol.md, step 5."
            )
        os.write(handle, ("analysis started\n" + "\n".join(code) + "\n").encode())
        os.fsync(handle)
        os.close(handle)
        return Path("data"), []
    if not mark.is_file():
        raise SystemExit("LRC00B_REANALYSIS is for tables that have been analysed before.")
    if len(reason.replace(" ", "")) < 10:
        raise SystemExit("LRC00B_REANALYSIS needs the reason of the correction, as a sentence.")
    k = 1
    while Path(f"reanalysis-{k}").exists():
        k += 1
    out = Path(f"reanalysis-{k}")
    out.mkdir()
    lines = [f"reanalysis {k} of saved tables: nothing is measured again", f"reason: {reason}"]
    lines += [f"code sha256: {line}" for line in code]
    (out / "reason.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out, lines


def changes(first, text):
    """Which judgements a reanalysis changes against the table of the first analysis."""
    if not Path(first).is_file():
        return ["the first analysis left no transplant table to compare with"]
    old = list(csv.DictReader(Path(first).read_text(encoding="utf-8").splitlines()))
    new = list(csv.DictReader(text.splitlines()))
    key = lambda r: (r["rule"], r["pair"], r["component"])
    if [key(r) for r in old] != [key(r) for r in new]:
        return ["the first analysis has other rows: the tables cannot be compared"]
    columns = [f"{name}_{end}" for end in ENDS for name in JUDGED]
    columns += [f"label_{end}_{task}" for end in ENDS for task in ON]
    differ = Counter(c for a, b in zip(old, new) for c in columns if a.get(c) != b.get(c))
    rows = sum(any(a.get(c) != b.get(c) for c in columns) for a, b in zip(old, new))
    return [
        f"rows whose judgement differs from the first analysis: {rows} of {len(new)}"
        + "".join(f"\n  {c}: {differ[c]}" for c in columns if differ[c])
    ]


def archive(solo):
    """The solo stage against the endpoints LRC-00 archived for the same pairs."""
    lines = []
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
        lines.append(
            f"against lrc00/{name}.csv (FP{precision}): rows {seen}  "
            f"rows with a different top-1 {tops}  largest difference in JS or ratio {worst:.1e}"
        )
        if 2 * seen != len(solo) or (precision == 64 and tops):
            raise SystemExit("the solo stage does not reproduce the archived endpoints: " + lines[-1])
    return lines


def main():
    stage = sys.argv[1]
    # Every check of the inputs comes first. Nothing is written or printed, and no judgement
    # is made, on tables that are not the registered panel.
    meta = json.loads(Path(f"data/{stage}_meta.json").read_text())
    solo_meta = json.loads(Path(f"data/{stage}_solo_meta.json").read_text())
    rows = gate.frames(stage, meta)
    tokens = registered(stage, meta, solo_meta, rows)
    solo = solo_table(stage, tokens)
    worst = freeze.solo_checks(f"data/{stage}_solo_checks.csv", len(tokens), stage)
    against = archive(solo) if stage != "confirm" else []
    # From here on the confirmation tables count as analysed.
    out, introduction = begin(stage)

    results = [analyse(rows, solo, rule) for rule in RULES]
    comparisons = [compare(result, solo) for result in results]
    # Where one task is judged and the other keeps a single family, the correction of
    # protocol v0.7 can change a judgement. The reading of the code before it is shown too.
    others = [
        analyse(rows, solo, result["rule"], pool="judged")
        if len(result["tasks"]) == 1 and any(result["kept"][t] for t in ON if t not in result["tasks"])
        else None
        for result in results
    ]
    transplants = table(results)
    if introduction:
        introduction += changes(f"data/{stage}_transplants.csv", transplants)

    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        print(f"LRC-00-B {stage} analysis")
        if stage != "confirm":
            print("a rehearsal on the exploration set: an implementation check, not a result")
        for line in introduction:
            print(line)
        gate.describe(stage, meta, rows, out)

        print("\nsolo stage")
        print(
            f"commit {solo_meta['commit']}  dirty files {solo_meta['dirty_files']}  "
            f"threads {solo_meta['threads']}  axis explained FP32 "
            f"{solo_meta['axis_explained_fp32']:.4f}  FP64 {solo_meta['axis_explained_fp64']:.4f}"
        )
        for line in against:
            print(line)
        print(f"full-swap check, largest probability difference: FP32 {worst[32]:.2e}  FP64 {worst[64]:.2e}")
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

        for result, rows_compared, other in zip(results, comparisons, others):
            report(result, rows_compared, other)
        print("\nconclusions")
        for result in results:
            for name in ("h1", "h2"):
                print(f"{RULES[result['rule']]:15}  hypothesis {name[1]}: {result['verdict'][name]}")
        print("the primary analysis is the difference rule; the both-ends rule is reported with it")
        if any(others):
            print(
                "one task is judged while the other keeps a single family: the verdict sections "
                "also show the reading of the code before protocol v0.7"
            )

    # The whole analysis exists before any of it is written.
    gate.save(stage, rows, out)
    with (out / f"{stage}_transplants.csv").open("w", newline="", encoding="utf-8") as f:
        f.write(transplants)
    sys.stdout.write(text.getvalue())


if __name__ == "__main__":
    main()
