"""Which words go on the map. Uses the single-input outputs and the input table, never an answer after a list."""

import re

import numpy as np
from judge09 import SETS, WIDTHS

LIMIT = 8  # most pairs that may share one single-input token
MARGIN = 0.10  # nat between the first and the second token


def kept(token, margin):
    """A candidate stays if its first token is letters only (A-Z, a-z, a leading space is allowed) and leads clearly."""
    return re.fullmatch("Ġ?[A-Za-z]+", token) is not None and margin >= MARGIN


def sets(space, top, begins, apart, wanted=SETS, limit=LIMIT):
    """Sets of four: two words with the same token, nearest outputs first, then a control for each of them.

    space: the three input cosines. top: single-input token. begins: whether that token begins a new word (a leading
    space) or goes on with the input word. apart: JS between the single-input outputs. A control is as close to its
    word as the partner is, and has another token of the same kind. Words are used once.
    Equal values go to the earlier word, so the words come in the order of their IDs.
    """
    i, j = np.triu_indices(len(top), 1)
    one = top[i] == top[j]
    i, j = i[one], j[one]
    taken = np.zeros(len(top), bool)
    out, used, passed = [], {}, 0
    for k in np.lexsort((j, i, apart[i, j])):
        a, b = int(i[k]), int(j[k])
        if taken[a] or taken[b] or used.get(top[a], 0) == limit:
            continue
        busy = taken.copy()
        busy[[a, b]] = True
        row = [a, b]
        for p, q in ((a, b), (b, a)):
            off = np.array([abs(m[p] - m[p, q]) / w for m, w in zip(space, WIDTHS)])
            ok = (off.max(0) <= 1) & (top != top[p]) & (begins == begins[p]) & ~busy
            if not ok.any():
                break
            c = int(np.argmin(np.where(ok, off.sum(0), np.inf)))
            row.append(c)
            busy[c] = True
        if len(row) < 4:
            passed += 1
            continue
        out.append(row)
        taken = busy
        used[top[a]] = used.get(top[a], 0) + 1
        if len(out) == wanted:
            break
    return np.array(out), passed
