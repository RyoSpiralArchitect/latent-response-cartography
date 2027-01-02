"""Streaming joins on the planned trial order. Validate the entire sampling tree."""

import csv
import gzip
import itertools
import json
from collections import Counter
from contextlib import ExitStack
from plan import (
    PATHS,
    Label,
    frames,
    require,
    manifest,
    archive,
    LOOKUP,
    RAW,
    LIMIT,
    MAX_EDGES,
    MAX_ADD,
)
from transitions import Pair, verify_lattice


def lines(folder, filename):
    plain = folder / filename
    gz = folder / (filename + ".gz")
    require(plain.is_file() != gz.is_file(), "missing or ambiguous " + filename)
    return (
        plain.open("rt", encoding="ascii", newline="")
        if plain.is_file()
        else gzip.open(gz, "rt", encoding="ascii", newline="")
    )


def traces(fp):
    reader = csv.reader(fp)
    require(tuple(next(reader)) == RAW, "trace header")

    def trial(row):
        require(len(row) == len(RAW), "trace width")
        return int(row[0])

    for n, chunk in itertools.groupby(reader, key=trial):
        trace = {}
        last = -1
        for _, k, x, y, u, v, j in chunk:
            tick = int(k)
            require(last < tick <= LIMIT, "sample order")
            trace[tick] = Pair(float(x), float(y), int(u), int(v), float(j))
            last = tick
        yield n, trace


def compare_prior(lab, path, obs, count):
    if lab.style == "hold" or path not in LOOKUP:
        return
    book = archive()[1][lab.split_trial if path == "split" else lab.trial]
    tag = "_turn" if path == "turn" else "_read"
    for tick, name in zip((0, LIMIT), LOOKUP[path], strict=True):
        dl, dj = obs[tick].compare(Pair(*book[name + tag]))
        count["overlap"] += 1
        count["max_abs_L"] = max(dl, count["max_abs_L"])
        count["max_abs_JS"] = max(dj, count["max_abs_JS"])


def panel(folder):
    _, items, _, plan = manifest()
    counts = Counter(max_abs_L=0.0, max_abs_JS=0.0)
    receipt = json.loads((folder / "run.json").read_bytes())
    with ExitStack() as stack:
        inputs = csv.reader(stack.enter_context(lines(folder, "labels.csv")))
        require(tuple(next(inputs)) == Label._fields, "labels header")
        # 08C repeats the parent points in the parent's original precision.
        # This stream is only for the replay check, never for the task scores.
        bridge = None
        if receipt.get("experiment") == "LRC-08C":
            bridge = csv.reader(stack.enter_context(lines(folder, "bridge.csv")))
            require(tuple(next(bridge)) == ("path", *RAW), "bridge header")
        data = {
            path: traces(stack.enter_context(lines(folder, path + ".csv")))
            for path in PATHS
        }
        for key in frames():
            for lab in items[key]:
                require(next(inputs) == list(map(str, lab)), "label join")
                observed = {}
                brackets = {}
                for path, stream in data.items():
                    n, trace = next(stream)
                    require(n == lab.trial, "trial order")
                    for row in trace.values():
                        row.valid(lab.X, lab.Y)
                        if lab.zero:
                            require(
                                row.top_p == row.top_n
                                and abs(row.pos - row.neg) <= 1e-8
                                and row.js <= 1e-12,
                                "fallback",
                            )
                            trace[0].compare(row)
                    brackets[path] = verify_lattice(trace, lab.deep(path))
                    counts["pairs"] += len(trace)
                    counts["refinements"] += len(trace) - len(lab.ticks(path))
                    counts["brackets"] += len(brackets[path])
                    if bridge is not None and lab.style != "hold" and path in LOOKUP:
                        legacy = {}
                        for k in (0, LIMIT):
                            row = next(bridge)
                            require(
                                row[:3] == [path, str(n), str(k)], "parent coordinate"
                            )
                            a, b, c, d, js = row[3:]
                            legacy[k] = Pair(
                                float(a), float(b), int(c), int(d), float(js)
                            )
                            legacy[k].valid(lab.X, lab.Y)
                        compare_prior(lab, path, legacy, counts)
                    else:
                        compare_prior(lab, path, trace, counts)
                    observed[path] = trace
                # These repeats use different paths or cache batches but identical inputs.
                for names in (("AB", "AC", "arc"), ("CD", "BD", "arc")):
                    k = 0 if names[0] == "AB" else LIMIT
                    for name in names[1:]:
                        observed[names[0]][k].compare(observed[name][k])
                observed["AB"][LIMIT].compare(observed["BD"][0])
                observed["AC"][LIMIT].compare(observed["CD"][0])
                observed["aim"][LIMIT // 2].compare(observed["sham"][LIMIT // 2])
                if lab.zero:
                    for path in PATHS:
                        if path != "split":
                            observed["arc"][0].compare(observed[path][0])
                yield lab, observed, brackets
        require(
            all(next(z, None) is None for z in [inputs, *data.values()]),
            "additional records",
        )
        require(bridge is None or next(bridge, None) is None, "trailing parent records")
    require(
        all(v == receipt[k] for k, v in counts.items()),
        "measured row counts or replay maxima",
    )
    require(
        counts["pairs"]
        == plan["base_pairs"] + plan["dense_extra_pairs"] + counts["refinements"]
        and counts["refinements"] <= MAX_ADD
        and counts["brackets"] <= MAX_EDGES,
        "budget",
    )
    require(counts["overlap"] == 43008, "parent replay count")
