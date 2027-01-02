"""Post-scoring numerical check of the selected counted map, using only the CSVs, JSON and NumPy.

For this panel the first list assigns X to the first key. verify.py establishes this
orientation from the rows of each list and checks all choices and intervals. This
additional check refits the per-context regressions with SVD and computes each
individual vote. Optionally compare every sign with an offline reader file.
"""

import argparse
import base64
import csv
import gzip
import json
from pathlib import Path
import re

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
N = 192
TOL = 1e-9


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(path):
    with gzip.open(DATA / path, "rt", encoding="ascii") as f:
        yield from csv.DictReader(f)


def product(a, b):
    # Explicit sums also avoid relying on a platform's matmul status flags.
    code = "ij,j->i" if np.ndim(b) == 1 else "ij,jk->ik"
    out = np.einsum(code, a, b, optimize=False)
    if not np.isfinite(out).all():
        raise ValueError("nonfinite product")
    return out


def center(a):
    return a - np.median(a, axis=-1, keepdims=True)


def inputs(ids):
    n = len(ids)
    keys = read(HERE / "roles.json")["keys"]
    key_id = {w: i for i, w in enumerate(keys)}
    word_id = {w: i for i, w in enumerate(ids)}
    cos = np.full((len(keys), n, 2), np.nan)
    for row in table("solo/keys.csv.gz"):
        cos[key_id[int(row["key"])], word_id[int(row["id"])]] = [
            float(row["full"]),
            float(row["pc30"]),
        ]
    odds = np.full((2 * N, 2, n, 2), np.nan)
    for start, stage in [(0, "find"), (N, "confirm")]:
        for row in table(stage + "/responses.csv.gz"):
            k, c, w = (int(row[x]) for x in ["pair", "context", "id"])
            if w not in word_id:
                continue  # Key controls are not voting.
            if not start <= k < start + N or c not in (0, 1):
                raise ValueError("wrong stage")
            dst = odds[k, c, word_id[w]]
            if not np.isnan(dst).all():
                raise ValueError("duplicate odds")
            dst[:] = float(row["odds0"]), float(row["odds1"])
    if not np.isfinite(odds).all() or not np.isfinite(cos).all():
        raise ValueError("nonfinite or missing data")
    close = cos.reshape(2 * N, 2, n, 2).transpose(0, 2, 1, 3).reshape(2 * N, n, 4)
    return (odds[..., 0] - odds[..., 1]) / 2, close


def refit(half, close):
    # Refit on the original rectangular matrices for both contexts in one call per key pair.
    design = np.concatenate([np.ones_like(close[..., :1]), close, close**2], axis=-1)
    left = np.empty_like(half)
    for i, matrix in enumerate(design):
        target = half[i].T
        beta, _, rank, _ = np.linalg.lstsq(matrix, target, rcond=None)
        if rank != 9:
            raise ValueError("rank of context fit")
        left[i] = (target - product(matrix, beta)).T
    scale = np.median(abs(center(left)), axis=(1, 2), keepdims=True)
    left /= scale
    lean = np.median(half / scale, axis=2)
    cross = lean[:N, 0] * lean[:N, 1]
    strength = max(cross.mean(), 0) * np.sqrt(N) / cross.std()
    fraction = strength**2 / (1 + strength**2)
    slopes = []
    for i in range(half.shape[2]):
        near = np.repeat(close[:, i, :2] - close[:, i, 2:], 2, axis=0)
        x = np.column_stack([lean.ravel(), near])
        z = np.column_stack([lean[:N, ::-1].ravel(), near[: 2 * N]])
        train, target = x[: 2 * N], left[:N, :, i].ravel()
        # The first coefficient follows the cross-context moment equation.
        b = np.linalg.lstsq(product(z.T, train), product(z.T, target), rcond=None)[0]
        first = b[0] * fraction
        rest = np.linalg.lstsq(train[:, 1:], target - first * train[:, 0], rcond=None)[
            0
        ]
        slopes.append([first, *rest])
        left[:, :, i] -= product(x, slopes[-1]).reshape(2 * N, 2)
    return np.array(slopes), np.sign(center(left))


def compare_view(view, find, confirm, votes):
    markup = view.read_text(encoding="utf-8")
    match = re.search(
        '<script type="application/json" id="data">(.*?)</script>', markup
    )
    if not match:
        raise ValueError("expected a rendered HTML file")
    d = json.loads(match[1])
    for name, result in [("find", find), ("confirm", confirm), ("votes", votes)]:
        src = d["votes"] if name == "votes" else d["bits"][name]
        displayed = np.frombuffer(base64.b64decode(src, validate=True), dtype="b")
        np.testing.assert_array_equal(result.ravel(), displayed)
        print(name, "matches reader", displayed.size)


def check(view):
    ids = sum(read(DATA / "solo/selection.json")["sets"], [])
    lock = read(DATA / "find/locked.json")
    decision = read(DATA / "confirm/decision.json")
    if len(ids) != 368 or lock["pick"]["best"] != 0:
        raise ValueError("expected the published counted map")
    coeff, sides = refit(*inputs(ids))
    np.testing.assert_allclose(coeff, lock["own"], rtol=0, atol=TOL)
    print("Maximum word coefficient error", abs(coeff - lock["own"]).max())
    find, confirm = np.split(sides, 2)
    cross = product(find[:, 0].T, find[:, 1]) / N
    agreement = 50 + 25 * (cross + cross.T)
    np.fill_diagonal(agreement, 0)
    mean = agreement.sum(0) / (len(ids) - 1)
    weight = agreement - (mean[:, None] + mean[None, :]) / 2
    np.fill_diagonal(weight, 0)
    error = max(
        abs(weight[int(row["i"]), int(row["j"])] - float(row["counted"]))
        for row in table("find/map.csv.gz")
    )
    if error > TOL:
        raise ValueError("counted map")
    print("Maximum weight error", error)
    votes = np.sign(
        np.round(np.einsum("kij,jm->kim", confirm[:, ::-1], weight, optimize=False), 6)
    )
    credit = votes * confirm
    rate = (1 + credit.mean()) * 50
    np.testing.assert_allclose(rate, decision["found"]["map"][0], rtol=0, atol=TOL)
    print("Correct, incorrect, tied", *(int((credit == x).sum()) for x in (1, -1, 0)))
    print("T", rate)
    if view is not None:
        compare_view(view, find, confirm, votes)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--viewer", type=Path)
    with np.errstate(all="raise"):
        check(cli.parse_args().viewer)
