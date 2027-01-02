"""State changes on the integer lattice. Never infer a crossing from a slope."""

from itertools import pairwise
import math
from typing import NamedTuple
from plan import GRID, GUARD, LIMIT, require


def sign(x):
    return int(x > 0) - int(x < 0)


class Pair(NamedTuple):
    pos: float
    neg: float
    top_p: int
    top_n: int
    js: float

    def state(self):
        return sign(self.pos), sign(self.neg), self.top_p, self.top_n

    def valid(self, x, y):
        require(
            math.isfinite(self.pos)
            and math.isfinite(self.neg)
            and 0 <= self.js <= math.log(2) + 1e-12,
            "finite response",
        )
        for score, top in ((self.pos, self.top_p), (self.neg, self.top_n)):
            require(
                0 <= top < 50304
                and (top != x or score > 0)
                and (top != y or score < 0),
                "leader conflict",
            )

    def compare(self, other):
        dl = max(abs(self.pos - other.pos), abs(self.neg - other.neg))
        dj = abs(self.js - other.js)
        require(
            dl <= 1e-8 and dj <= 1e-10 and self.state() == other.state(),
            "response drift",
        )
        return dl, dj


def changes(obs, ticks):
    return [(u, v) for u, v in pairwise(ticks) if obs[u].state() != obs[v].state()]


def descend(obs, edges):
    """Refine both children if a new state appeared. Keep completed leaves."""
    result = []
    for u, v in edges:
        if v - u == 1:
            result.append((u, v))
            continue
        mid = (u + v) // 2
        result.extend(changes(obs, (u, mid, v)))
    return result


def requested(edges):
    return [(u + v) // 2 for u, v in edges if v - u > 1]


def verify_lattice(obs, deep):
    initial = GUARD if deep else GRID
    required = set(initial)
    require(required <= obs.keys(), "missing fixed sample")
    cur = changes(obs, initial)
    while todo := requested(cur):
        required.update(todo)
        require(required <= obs.keys(), "missing refinement")
        cur = descend(obs, cur)
    require(required == obs.keys(), "unscheduled observation")
    require(
        cur == changes(obs, sorted(obs))
        and all(0 <= u < v <= LIMIT and v == u + 1 for u, v in cur),
        "resolution",
    )
    return [u for u, v in cur]
