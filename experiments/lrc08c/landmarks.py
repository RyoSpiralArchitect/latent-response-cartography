"""Descriptive follow-up. Match both queries' leaders at either end of a change."""

from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_c as c
from plan_c import q, require, WIDTHS
from primary import write_csv
from readings import lines

FILES = ("tracked.csv", "changes.csv", "phases.csv")
ROUTES = ("AB", "AC", "BD", "CD", "arc")


def compare(narrow, broad, previous):
    """The pair of IDs at each end must match. Never treat a different FP64 pair as a miss."""
    if broad != narrow:
        return "other"
    return "same" if previous == broad else "different"


def counts(rows):
    out = dict(n=len(rows))
    positions = [float(r["deg1"]) for r in rows]
    out.update(first=min(positions), median=median(positions), last=max(positions))
    for w in WIDTHS:
        by_result = Counter(r[f"w{w}"] for r in rows)
        require(set(by_result) <= {"same", "other", "different"}, "comparison state")
        out[f"eligible{w}"] = len(rows) - by_result["other"]
        out[f"same{w}"] = by_result["same"]
    return out


def rows(data, name):
    with lines(data, name + ".csv") as stream:
        yield from csv.DictReader(stream)


def key(r):
    return r["trial"], r["path"], int(r["left"])


def target(label):
    pair = label["X"], label["Y"]
    return pair if int(label["polarity"]) == 1 else pair[::-1]


def paired(labels, records, path):
    """Keep gains and losses separate at the two phases in the primary contrast."""
    points = {}
    start, end = q.LIMIT // 4, q.LIMIT * 3 // 4
    for r in records:
        tick, trial = int(r["tick"]), r["trial"]
        if tick not in (start, end):
            continue
        require((trial, tick) not in points, "repeated phase")
        points[trial, tick] = (r["top_p"], r["top_n"]) == target(labels[trial])
    require(len(points) == 2 * len(labels), "phase coverage")
    totals = defaultdict(Counter)
    for trial, lab in labels.items():
        totals[lab["style"]][points[trial, start], points[trial, end]] += 1
    return [
        dict(
            style=s,
            path=path,
            pairs=sum(v.values()),
            neither=v[False, False],
            gain=v[False, True],
            loss=v[True, False],
            both=v[True, True],
        )
        for s, v in sorted(totals.items())
    ]


def derive(data, out):
    chosen = {
        r["trial"]: r
        for r in rows(data, "labels")
        if r["focus"] != "-" or int(r["trial"]) in q.SPECIAL
    }
    require(
        Counter(r["focus"] for r in chosen.values()) == {"B": 8, "D": 42, "-": 2},
        "previous selection",
    )
    events = {}
    needed = defaultdict(set)
    for r in rows(data, "events"):
        trial, path, j = key(r)
        if trial not in chosen or r["top0"] == r["top1"]:
            continue
        if path not in ROUTES and not (path == "sham" and int(trial) in q.SPECIAL):
            continue
        require(key(r) not in events, "one changed query per observed bracket")
        events[key(r)] = r
        for w in WIDTHS:
            needed[path].update((trial, str(t)) for t in c.bounds(j, w))
    locations = {key(r): r for r in rows(data, "locations") if key(r) in events}
    old, new = {}, {}
    for r in rows(data, "widths"):
        if key(r) in events:
            k = (*key(r), int(r["width"]), int(r["tick"]))
            require(k not in old, "repeated comparison")
            old[k] = r["top_p"], r["top_n"]
    for path, want in needed.items():
        for r in rows(data, path):
            if (r["trial"], r["tick"]) in want:
                k = r["trial"], path, int(r["tick"])
                require(k not in new, "repeated primary")
                new[k] = r["top_p"], r["top_n"]
    require(len(old) == len(events) * 2 * len(WIDTHS), "four widths")

    output, changes = [], defaultdict(list)
    for k in sorted(events, key=lambda a: (int(a[0]), a[1], a[2])):
        trial, path, j = k
        label, loc, e = chosen[trial], locations[k], events[k]
        goal = target(label)
        narrow = tuple(new[trial, path, t] for t in c.bounds(j, 1))
        lead = "".join(str(int(pair == goal)) for pair in narrow)
        require(lead == e["lead0"] + e["lead1"], "both leader outcomes")
        rec = dict(
            trial=trial,
            focus=label["focus"],
            path=path,
            left=j,
            right=j + 1,
            deg0=loc["half_deg0"],
            deg1=loc["half_deg1"],
            phase0=loc["phase_deg0"],
            phase1=loc["phase_deg1"],
            want_p=goal[0],
            want_n=goal[1],
            p0=narrow[0][0],
            n0=narrow[0][1],
            p1=narrow[1][0],
            n1=narrow[1][1],
            lead=lead,
            jump_js=e["jump_js"],
        )
        for w in WIDTHS:
            ends = c.bounds(j, w)
            broad = tuple(new[trial, path, t] for t in ends)
            previous = tuple(old[trial, path, j, w, t] for t in ends)
            rec[f"w{w}"] = compare(narrow, broad, previous)
        output.append(rec)
        if label["focus"] != "-" and path in ROUTES and lead in ("01", "10"):
            changes[label["focus"], path, lead].append(rec)

    summary = [
        dict(focus=f, path=p, lead=s, **counts(vals))
        for (f, p, s), vals in sorted(changes.items())
    ]
    out.mkdir()
    write_csv(out, FILES[0], output)
    write_csv(out, FILES[1], summary)
    labels = {r["trial"]: r for r in rows(data, "labels")}
    pairs = [r for p in ("aim", "sham") for r in paired(labels, rows(data, p), p)]
    write_csv(out, FILES[2], pairs)


if __name__ == "__main__":
    derive(c.DATA, Path(sys.argv[1]))
