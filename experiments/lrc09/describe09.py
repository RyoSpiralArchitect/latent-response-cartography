"""Descriptive readouts specified before CONFIRM. They cannot change any verdict."""

import itertools
from collections import Counter
import numpy as np
import judge09 as j
from pool09 import sets


def bias(half, close):
    """07c lookback formula with A, B and one order each. Means here, medians in the gate."""
    lean = half.mean(2)
    y = half - lean[:, :, None]
    word = np.mean(y[:, 0] * y[:, 1])
    cross = lean[:, 0] * lean[:, 1]
    cue = close[:, :, 0] - close[:, :, 1]
    cue -= cue.mean(1, keepdims=True)
    coef = np.linalg.lstsq(cue.reshape(-1, 2), y.mean(1).ravel(), rcond=None)[0]
    left = y - (cue @ coef)[:, None, :]
    cov = (left[:, 0] * left[:, 1]).sum(1) / (half.shape[-1] - 1)
    spread = np.sqrt(max(np.polyfit(cross, cov, 1)[0], 0))
    return dict(
        word=word,
        lean=cross.mean(),
        ratio=cross.mean() / word,
        spread=spread,
        coef=coef,
    )


def leftovers(cos, top, begins, agreement, usual):
    no_controls = one_end = 0
    values = []
    both = []
    residual = agreement - usual
    for a, b in itertools.combinations(range(len(top)), 2):
        if top[a] != top[b] or (a % 4 == 0 and b == a + 1):
            continue
        options = j.controls(cos, top, begins, a, b)
        baseline = [
            residual[i, other].mean() for i, other in zip((a, b), options) if len(other)
        ]
        if not baseline:
            no_controls += 1
            continue
        delta = residual[a, b] - np.mean(baseline)
        values.append(delta)
        if len(baseline) == 1:
            one_end += 1
        else:
            both.append(delta)
    return dict(
        n=len(values),
        one_end=one_end,
        none=no_controls,
        delta=np.mean(values) if values else None,
        both_delta=np.mean(both) if both else None,
    )


def bos_data(d):
    from types import SimpleNamespace

    return SimpleNamespace(places=d.places, cos=d.cos, tops=[d.tops[1]], js=[d.js[1]])


def bos_plan(d, first):
    from score09 import Reader

    ids = np.argsort(np.asarray(d.ids))
    top = np.asarray(d.tops[1])[ids]
    begins = np.asarray(d.begins[1])[ids]
    dist = np.asarray(d.js[1])[np.ix_(ids, ids)]
    options = np.asarray(d.cos)[:, ids][:, :, ids]
    groups, skipped = sets(options, top, begins, dist)
    info = dict(groups=ids[groups].tolist() if len(groups) else [], skipped=skipped)
    if len(groups):
        info["beta"] = Reader(bos_data(d)).coefficients(first)
    return info


def by_bos(d, first, second, cos, lock):
    # All measured words remain available as controls. Exclude same-BOS-top pairs from the FIND fit.
    from score09 import products

    top = np.asarray(d.tops[1])
    begins = np.asarray(d.begins[1])
    groups = lock["groups"]
    info = dict(
        n=len(groups),
        skipped=lock["skipped"],
        delta=None,
        unchanged=int(np.sum(np.asarray(d.tops[0]) == top)),
    )
    if not groups:
        return info
    usual = j.reader(products(d), top)(j.agreement(first))
    i, k = np.triu_indices(len(top), 1)
    matches = (
        np.max(np.abs(usual[i, k] - products(d) @ np.asarray(lock["beta"]))) < 1e-9
    )
    if not matches:
        raise ValueError("BOS reader")
    left = j.agreement(second) - usual
    values = []
    for a, b, _, _ in groups:
        controls = j.controls(cos, top, begins, a, b)
        values.append(
            left[a, b]
            - 0.5 * (left[a, controls[0]].mean() + left[b, controls[1]].mean())
        )
    info["delta"] = np.mean(values)
    return info


def bins(weight, top, agreement):
    a, b = np.triu_indices(len(top), 1)
    values = weight[a, b]
    same = top[a] == top[b]
    x = agreement[a, b]
    out = []
    for i, idx in enumerate(np.array_split(np.argsort(-values, kind="stable"), 20), 1):
        m = idx[same[idx]]
        k = idx[~same[idx]]
        out.append(
            [
                i,
                values[idx].min(),
                values[idx].max(),
                len(idx),
                x[idx].mean(),
                len(m),
                x[m].mean() if len(m) else "",
                len(k),
                x[k].mean() if len(k) else "",
            ]
        )
    return out


def changes(rows):
    x = np.asarray([r[3:] for r in rows], float)
    return dict(
        n=len(rows),
        quartiles=np.quantile(x[:, 0], [0.25, 0.5, 0.75]),
        leaders=int(x[:, 1].sum()),
        binary=int(x[:, 2].sum()),
    )


def describe(
    d, f, c, first, second, before, after, reader, locked, maps, usual, nearer
):
    top = reader.top
    begins = np.asarray(d.begins[0])
    cos = np.asarray(d.cos)
    best = locked["pick"]["best"]
    m = maps[best]
    a, b = np.triu_indices(len(top), 1)
    edge = np.quantile(cos[0, a, b], 0.90)
    pairs = dict(
        near_outside=sum(int(cos[0, i, k] < edge) for i, k in locked["near"]),
        cutoff=edge,
        far_tokens=len({top[i] for i, k in locked["far"]}),
        far_counts=dict(Counter(str(top[i]) for i, k in locked["far"])),
    )
    agreement = j.agreement(second)
    keys = j.interval(j.by_set(j.keyed(nearer, after)))
    without = j.without(nearer, after)
    votes, own = j.told(m, without), j.again(without)
    removed = dict(
        T=votes.mean(),
        O=own.mean(),
        S=j.share(votes, own).mean() if own.mean() != 50 else None,
    )
    curve = {}
    for n in (48, 96, 192):
        fitted = j.maps(first[:n], reader.expected, reader.js)[best]
        curve[str(n)] = j.told(fitted, second).mean()
    x, y = j.raw(np.asarray(f.half)), j.raw(np.asarray(c.half))
    rawmap = j.maps(x, reader.expected, reader.js)[locked["raw"]["best"]]
    raw = dict(
        T=j.told(rawmap, y).mean(),
        O=j.again(y).mean(),
        delta=j.gap(y, cos, top, begins, reader.expected(j.agreement(x))).mean(),
    )
    shown = set(d.ids)
    output = {
        key: changes(rows)
        for key, rows in [
            ("all", c.output),
            ("words", [v for v in c.output if v[2] in shown]),
            ("keys", [v for v in c.output if v[2] not in shown]),
        ]
    }
    return dict(
        key_only=keys,
        removed=removed,
        curve=curve,
        raw=raw,
        pairs=pairs,
        lean=bias(np.asarray(c.half), np.asarray(c.close)),
        remaining=leftovers(cos, top, begins, agreement, usual),
        bos=by_bos(d, first, second, cos, locked["bos"]),
        output=output,
    ), bins(m, top, agreement)
