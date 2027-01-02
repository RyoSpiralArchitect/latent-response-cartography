"""State construction from list contrasts. Verify fitted coefficients by their normal equations."""

import itertools
import math
from statistics import median
from plan09 import need

TOL = 1e-9
dot = math.sumprod


def avg(row):
    return math.fsum(row) / len(row)


def center(x):
    mid = median(x)
    return [v - mid for v in x]


def check(x, y, at="comparison"):
    """Match structure and finite values, using absolute errors in the reported units."""
    if isinstance(y, dict):
        need(isinstance(x, dict) and set(x) == set(y), (at, "fields"))
        return max((check(x[k], v, f"{at}/{k}") for k, v in y.items()), default=0.0)
    if isinstance(y, (list, tuple)):
        need(isinstance(x, (list, tuple)) and len(x) == len(y), (at, "shape"))
        return max(
            (check(v, w, f"{at}/{i}") for i, (v, w) in enumerate(zip(x, y))),
            default=0.0,
        )
    if isinstance(y, float):
        need(
            type(x) in (float, int) and math.isfinite(y) and abs(x - y) <= TOL,
            (at, x, y),
        )
        return abs(x - y)
    need(type(x) is type(y) and x == y, (at, x, y))
    return 0.0


def orthogonal(residual, column):
    x = dot(residual, column)
    scale = max(1.0, math.sqrt(dot(column, column) * dot(residual, residual)))
    need(abs(x) <= TOL * scale, ("normal equation", x, scale))


def solve(a, b):
    # Partial pivoting for the three per-word moments.
    matrix = [list(row) + [value] for row, value in zip(a, b, strict=True)]
    for j in range(len(b)):
        k = max(range(j, len(b)), key=lambda i: abs(matrix[i][j]))
        matrix[j], matrix[k] = matrix[k], matrix[j]
        div = matrix[j][j]
        need(div != 0, "singular moment system")
        matrix[j] = [x / div for x in matrix[j]]
        for k, r in enumerate(matrix):
            if k != j:
                matrix[k] = [x - r[j] * y for x, y in zip(r, matrix[j])]
    return [row[-1] for row in matrix]


def standardized(data, fits):
    """Residuals, lean and the two pair differences, one array per context."""
    values = []
    leans = []
    diffs = []
    for y, close, beta in zip(data.half, data.close, fits, strict=True):
        x = [list(a) + list(b) for a, b in close]
        design = [[1.0] + v + [z * z for z in v] for v in x]
        delta = [[a - c, b - d] for a, b, c, d in x]
        need(len(beta) == 9 and all(len(row) == 2 for row in beta), "list fit")
        residual = []
        for actual, coeff in zip(y, zip(*beta), strict=True):
            r = [obs - dot(row, coeff) for obs, row in zip(actual, design, strict=True)]
            for col in zip(*design):
                orthogonal(r, col)
            residual.append(r)
        scale = median(abs(x) for r in residual for x in center(r))
        need(scale > 0, "zero scale")
        for actual, row in zip(y, residual, strict=True):
            values.append([x / scale for x in row])
            leans.append(median(actual) / scale)
            diffs.append(delta)
    return values, leans, diffs


def apply(data, linear, own, find):
    values, lean, diffs = standardized(data, linear)
    n = len(lean)
    need(
        len(own) == len(values[0]) and all(len(v) == 3 for v in own),
        "word coefficients",
    )
    cross = [x * y for x, y in zip(lean[::2], lean[1::2])]
    mu = avg(cross)
    sd = math.sqrt(avg([(x - mu) ** 2 for x in cross]))
    z = max(mu, 0.0) * math.sqrt(len(cross)) / sd
    shrink = z * z / (1 + z * z)
    back = [lean[k ^ 1] for k in range(n)]
    for w, beta in enumerate(own):
        a, b = zip(*(v[w] for v in diffs))
        cols = [lean, a, b]
        row = [v[w] for v in values]
        if find:
            instrument = [back, a, b]
            first = solve(
                [[dot(v, u) for u in cols] for v in instrument],
                [dot(v, row) for v in instrument],
            )[0]
            check(beta[0], first * shrink, "shrunk coefficient")
        r = [v - dot(x, beta) for v, x in zip(row, zip(*cols), strict=True)]
        if find:
            orthogonal(r, a)
            orthogonal(r, b)
        for k, u in enumerate(r):
            values[k][w] = u
    return [center(v) for v in values]


def centered(points):
    mid = list(map(avg, zip(*points)))
    return [[x - m for x, m in zip(v, mid)] for v in points]


def expected(d, observed, beta):
    """Verify all 467 equations without building a 67,528 x 467 design matrix."""
    raw = centered(d.places)
    width = 30
    scale = math.sqrt(avg([dot(x, x) for x in raw]) / width)
    words = [[v / scale for v in x] for x in raw]
    h = [[0.0] * width for _ in range(width)]
    for (a, b), c in zip(
        itertools.combinations_with_replacement(range(width), 2), beta[:-2], strict=True
    ):
        h[a][b] = h[b][a] = c * (2 if a == b else 1)
    proj = [[dot(row, x) for row in h] for x in words]
    n = len(words)
    y = [[0.0] * n for _ in words]
    residual = [[0.0] * n for _ in words]
    other = []
    cos = []
    for a, b in itertools.combinations(range(n), 2):
        c = d.cos[0][a][b]
        v = dot(proj[a], words[b]) + c * beta[-2] + beta[-1]
        y[a][b] = y[b][a] = v
        if d.tops[0][a] != d.tops[0][b]:
            e = observed[a][b] - v
            residual[a][b] = residual[b][a] = e
            other.append(e)
            cos.append(c)
    orthogonal(other, [1.0] * len(other))
    orthogonal(other, cos)
    cols = list(zip(*words))
    # Symmetric residual matrix includes both orientations, including the factor of two on the diagonal.
    for col in cols:
        product = [dot(row, col) for row in residual]
        for x in cols:
            orthogonal(product, x)
    return y


def learned(d, values, form):
    """Check all 900 coefficients against FIND, then predict the side from keys alone."""
    words = centered(d.places)
    ws = list(zip(*words))
    keys = [[u - v for u, v in zip(a, b)] for a, b in d.keys]
    need(len(form) == 30 and all(len(x) == 30 for x in form), "key form")
    need(len(keys) == len(values), "FIND / CONFIRM size")
    result = []
    for key in keys:
        along = [dot(key, col) for col in zip(*form)]
        result.append([dot(w, along) for w in words])
    n = len(keys) // 2
    residual = [
        [0.5 * (a + b) - pred for a, b, pred in zip(x, y, z)]
        for x, y, z in zip(values[::2], values[1::2], result[:n], strict=True)
    ]
    for x in ws:
        prod = [dot(row, x) for row in residual]
        for col in zip(*keys[:n]):
            orthogonal(prod, col)
    return [center(row) for row in result[n:]]
