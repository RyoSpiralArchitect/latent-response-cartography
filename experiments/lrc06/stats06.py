"""Paired ratios. Sample whole groups with replacement, never individual edges."""

from math import fsum
from random import Random


def ratio(a, b):
    return a / b if b else None


def avg(v):
    x = list(v)
    return ratio(fsum(x), len(x))


def interval(samples):
    if not samples or None in samples:
        return None
    x = sorted(samples)
    j = len(x) // 40
    return [x[j], x[-1 - j]]


def ratios(rows, columns, seed, draws=20000):
    """rows are [denominator, numerator1, ...] per group. Also permits signed counts."""
    if len(rows[0]) != 1 + len(columns) or not all(
        len(row) == len(rows[0]) for row in rows
    ):
        raise ValueError("bootstrap shape")
    rng = Random(seed)
    sums = [sum(col) for col in zip(*rows, strict=True)]
    estimates = [[] for _ in columns]
    empty = 0
    for _ in range(draws):
        sample = rng.choices(rows, k=len(rows))
        n, *values = (sum(col) for col in zip(*sample, strict=True))
        empty += int(n == 0)
        for out, val in zip(estimates, values, strict=True):
            out.append(ratio(val, n))
    result = {
        name: dict(count=count, estimate=ratio(count, sums[0]), ci95=interval(xs))
        for name, count, xs in zip(columns, sums[1:], estimates, strict=True)
    }
    return dict(
        groups=len(rows),
        n=sums[0],
        draws=draws,
        seed=seed,
        empty=empty,
        estimates=result,
    )
