"""Matched contrasts. Resample directions, not queries, frames, or lists."""

import itertools
import math
from random import Random

import plan08 as a
from plan08 import require

SCALES = ("read", "minus_turn", "minus_split")
KEYS = (
    "distance_outer",
    "distance_inner",
    "midpoint_near",
    "midpoint_far",
    "interaction",
    "advantage",
)
SMALL = 0.02


def contrasts(cells):
    """The first six are prespecified comparisons; the last three sum up both paths."""
    start, wide, moved, end = cells
    d0, d1, m0, m1 = wide - start, end - moved, moved - start, end - wide
    parts = dict(zip(KEYS, [d0, d1, m0, m1, d1 - d0, wide - moved], strict=True))
    require(
        d1 - d0 == m1 - m0 and d0 + d1 - m0 - m1 == 2 * (wide - moved),
        "contrast algebra",
    )
    return dict(
        **parts,
        total=end - start,
        distance_share=(d0 + d1) / 2,
        midpoint_share=(m0 + m1) / 2,
    )


def family(groups):
    series = {}
    primary = set()
    for style, scale in itertools.product(a.STYLES, SCALES):
        for i in a.GROUPS:
            cells = []
            for name in a.PRIMARY:

                def n(method, arm):
                    row = groups[i, style, arm, method, name]
                    require(
                        row["pairs"] == 16 and 0 <= row["binary"] <= 32, "group counts"
                    )
                    return row["binary"]

                count = n("read", "map")
                if scale == "minus_turn":
                    count -= n("turn", "map")
                if scale == "minus_split":
                    count -= n("read", "split")
                cells.append(count)
            for key, val in contrasts(cells).items():
                ident = style, scale, key
                series.setdefault(ident, []).append(val)
                if (
                    style in ("short", "fresh")
                    and scale != "minus_split"
                    and key in KEYS
                ):
                    primary.add(ident)
    require(len(primary) == 24, "family dimension")
    return series, primary


def bootstrap(series, primary, den, draws=a.DRAW_COUNT):
    """Columns are paired group counts. Use fixed SEs for the max statistic."""
    names = list(series)
    values = list(series.values())
    require(
        primary and primary <= series.keys() and den > 0 and draws >= 40,
        "bootstrap inputs",
    )
    rows = list(zip(*values, strict=True))
    n = len(rows)
    require(
        n > 1 and all(math.isfinite(x) for v in values for x in v), "nonfinite group"
    )
    totals = [sum(v) for v in values]
    # Standard error of the group mean multiplied by n, in counts per group.
    errors = [
        math.sqrt(math.fsum((x - total / n) ** 2 for x in v))
        for v, total in zip(values, totals, strict=True)
    ]
    checked = [j for j, k in enumerate(names) if k in primary and errors[j] > 0]
    maxima = []
    rng = Random(a.SEED)
    estimates = [[] for _ in names]
    for _ in range(draws):
        sample = rng.choices(rows, k=n)
        sums = [sum(col) for col in zip(*sample, strict=True)]
        maxima.append(
            max((abs(sums[j] - totals[j]) / errors[j] for j in checked), default=0.0)
        )
        for store, x in zip(estimates, sums, strict=True):
            store.append(x)
    critical = sorted(maxima)[math.ceil(0.95 * draws) - 1]
    result = {}
    size = den * n
    for j, k in enumerate(names):
        samples = sorted(estimates[j])
        lo = draws // 40
        row = dict(
            numerator=totals[j],
            denominator=size,
            estimate=totals[j] / size,
            ci_low=samples[lo] / size,
            ci_high=samples[-1 - lo] / size,
            se=errors[j] / size,
            sim_low=None,
            sim_high=None,
        )
        if k in primary:
            row.update(
                sim_low=(totals[j] - critical * errors[j]) / size,
                sim_high=(totals[j] + critical * errors[j]) / size,
            )
        result[k] = row
    return result, critical


def decide(stats):
    gates = {}
    for key in KEYS:
        items = [
            stats[style, scale, key]
            for style in ("short", "fresh")
            for scale in ("read", "minus_turn")
        ]
        valid = all(x["se"] > 0 for x in items)
        gates[key] = dict(
            positive=valid and all(x["sim_low"] > 0 for x in items),
            negative=valid and all(x["sim_high"] < 0 for x in items),
            small=valid
            and all(x["sim_low"] >= -SMALL and x["sim_high"] <= SMALL for x in items),
        )
    winner = "withheld"
    if gates["advantage"]["positive"] and gates["distance_outer"]["positive"]:
        winner = "distance"
    if gates["advantage"]["negative"] and gates["midpoint_near"]["positive"]:
        winner = "midpoint"
    return dict(larger=winner, gates=gates)


def analyze(groups, draws=a.DRAW_COUNT):
    columns, primary = family(groups)
    result, critical = bootstrap(columns, primary, 32, draws)
    verdict = dict(
        **decide(result),
        draws=draws,
        groups=len(a.GROUPS),
        seed=a.SEED,
        family_size=len(primary),
        max_multiplier=critical,
        small=SMALL,
    )
    table = [
        dict(style=style, scale=scale, contrast=name, **row)
        for (style, scale, name), row in result.items()
    ]
    return table, verdict
