"""Independent offline replay of the selection, gates, FIND lock and five CONFIRM intervals."""

import csv
import gzip
import itertools
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan09 as p
from plan09 import need
import rows09 as io
import select09 as sel
import source09 as src
import audit_fits09 as fits
import audit_maps09 as a
from audit_fits09 import center, check


def source(r, stage, ids):
    # Derive the sign from both occurrences of both keys, independently of first_is_x.
    raw = {}
    for (k, c, w), row in io.responses(io.data(stage), r, stage, ids):
        raw[k, c, w] = row
    start = p.N * p.STAGES.index(stage)
    lookup = {}
    want = set(r["keys"][2 * start : 2 * (start + p.N)])
    for (k, w), row in io.checked(
        io.data("solo"), io.KEYS, itertools.product(r["keys"], ids)
    ):
        if k in want:
            lookup[k, w] = io.real(row)
    result = SimpleNamespace(own=[], half=[], close=[], output=[])
    for k in range(start, start + p.N):
        first, second = r["keys"][2 * k : 2 * k + 2]
        result.close.append([[lookup[first, i], lookup[second, i]] for i in ids])
        values = []
        for c in (0, 1):
            frame = p.design(r, k, c)
            x, y = r["answers"][4 * k + 2 * c : 4 * k + 2 * c + 2]
            positive = []
            for prefix in frame["lists"]:
                left, right = prefix[::4], prefix[2::4]
                mapping = [
                    v == x if w == first else v == y
                    for w, v in zip(left, right)
                    if w in (first, second)
                ]
                need(len(mapping) == 4 and len(set(mapping)) == 1, "key consistency")
                positive.append(mapping[0])
            need(sum(positive) == 1, "assignment reversal")
            v = []
            for i in ids + [first, second]:
                lo, u, h, w, d = raw.pop((k, c, i))
                v.append((lo - h) * (0.5 if positive[0] else -0.5))
                result.output.append((k, c, i, d, u != w, a.sign(lo) != a.sign(h)))
            values.append(v)
        result.half.append([x[:-2] for x in values])
        result.own.append([x[-2:] for x in values])
    need(not raw, "unconsumed responses")
    return result


def map_file(folder, weights):
    n = len(weights[0])
    diff = 0.0
    with gzip.open(folder / "map.csv.gz", "rt") as f:
        rows = csv.reader(f)
        need(next(rows) == ["i", "j", "counted", "embedding", "solo"], "map header")
        for (i, k), row in zip(itertools.combinations(range(n), 2), rows, strict=True):
            need(list(map(int, row[:2])) == [i, k], "map key")
            for m, v in zip(weights, io.real(row[2:]), strict=True):
                diff = max(diff, abs(v - m[i][k]))
    need(diff <= fits.TOL, ("map replay", diff))
    return diff


def raw(data):
    return a.sides([center(x) for pair in data.half for x in pair])


def bos_plan(d, sides, lock):
    order = sorted(range(len(d.ids)), key=d.ids.__getitem__)
    top = [d.tops[1][i] for i in order]
    begins = [d.begins[1][i] for i in order]
    cos = [[[m[i][k] for k in order] for i in order] for m in d.cos]
    pairs = (
        (d.js[1][order[i]][order[k]], i, k)
        for i, k in itertools.combinations(range(len(order)), 2)
        if top[i] == top[k]
    )
    indices, skipped = sel.choose(pairs, cos, top, begins)
    groups = [[order[i] for i in row] for row in indices]
    need(
        lock["groups"] == groups and lock["skipped"] == skipped,
        "BOS quartet membership",
    )
    if groups:
        alt = SimpleNamespace(tops=[d.tops[1]], cos=d.cos, places=d.places)
        return fits.expected(alt, a.agreement(sides), lock["beta"])
    return None


def replay_find(d, f, lock):
    values = fits.apply(f, lock["linear"], lock["own"], True)
    signs = a.sides(values)
    gate = a.gate(f, signs)
    err = check(lock["gate"], gate, "FIND gate")
    base = raw(f)
    left = fits.standardized(f, lock["linear"])[0]
    simple = a.sides([center(z) for z in left])
    err = max(
        err,
        check(lock["raw_O"], a.rate(a.same(base))),
        check(lock["beside_O"], a.rate(a.same(simple))),
    )
    if not gate["go on"]:
        need(set(lock) == {"linear", "own", "raw_O", "beside_O", "gate"}, "FIND stop")
        return {"gate": gate, "error": err}
    weights, expected = a.choose(d, signs, lock["pick"])
    raw_weights, raw_expected = a.choose(d, base, lock["raw"])
    near, far = a.ends(d, weights[lock["pick"]["best"]])
    need(near == lock["near"] and far == lock["far"], "extreme pair selection")
    nearer = fits.learned(d, values, lock["form"])
    return dict(
        gate=gate,
        error=err,
        weights=weights,
        expected=expected,
        nearer=nearer,
        sides=signs,
        raw_weights=raw_weights,
        raw_expected=raw_expected,
        bos=bos_plan(d, signs, lock["bos"]),
    )


def replay_confirm(d, c, lock, first, result):
    values = fits.apply(c, result["linear"], lock["own"], False)
    x = a.sides(values)
    gate = a.gate(c, x)
    err = max(first["error"], check(result["gate"], gate, "CONFIRM gate"))
    if not gate["go on"]:
        need(
            set(result) == {"gate", "linear", "read"}
            and result["read"] == a.verdict({}, False),
            "CONFIRM stop",
        )
        return err
    votes = [a.votes(m, x) for m in first["weights"]]
    tell = votes[lock["pick"]["best"]]
    own = a.same(x)
    found = {
        "map": a.rate(tell),
        "share": a.rate(a.fraction(tell, own)),
        "word": a.interval(a.contrast(x, d, first["expected"])),
    }
    for key in ("near", "far"):
        found[key] = a.interval([a.held(x, i, k) for i, k in lock[key]])
    err = max(
        err,
        check(result["found"], found, "CONFIRM intervals"),
        check(result["rates"], [a.mean(v) for v in votes], "CONFIRM maps"),
    )
    need(result["read"] == a.verdict(found, True), "verdict")
    from audit_details09 import details

    err = max(
        err,
        check(result["details"], details(d, c, x, values, first, lock), "descriptive"),
    )
    return err


def audit_find(r, ids):
    here = io.data("find")
    io.receipt(here, "find", r, ids)
    d = src.dictionary(r, ids)
    lock = p.read(here / "locked.json")
    first = replay_find(d, source(r, "find", ids), lock)
    if first["gate"]["go on"]:
        first["error"] = max(first["error"], map_file(here, first["weights"]))
    else:
        need(not (here / "map.csv.gz").exists(), "map after stop")
    return first


def audit(stage):
    r = p.inventory()
    ids = sel.audit(io.data("solo"), r, True)
    if stage == "solo":
        return
    need(len(ids) >= 184, "pool stop")
    first = audit_find(r, ids)
    print("FIND", first["gate"], "absolute difference", first["error"], flush=True)
    if stage == "find":
        return
    need(first["gate"]["go on"], "FIND stop")
    dest = io.data("confirm")
    io.receipt(dest, "confirm", r, ids)
    d = src.dictionary(r, ids)
    lock = p.read(io.data("find") / "locked.json")
    result = p.read(dest / "decision.json")
    c = source(r, "confirm", ids)
    err = replay_confirm(d, c, lock, first, result)
    if result["gate"]["go on"]:
        from audit_details09 import tables

        x = a.sides(fits.apply(c, result["linear"], lock["own"], False))
        tables(dest, d, x, first, lock)
    print(
        "CONFIRM",
        result["gate"],
        "absolute difference",
        err,
        result["read"],
        flush=True,
    )


if __name__ == "__main__":
    need(
        len(sys.argv) == 2 and sys.argv[1] in ("solo", "find", "confirm"),
        "pass solo, find or confirm",
    )
    audit(sys.argv[1])
