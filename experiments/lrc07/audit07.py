"""An alternative count from the raw rows. No imports from the measurement or scoring code."""

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def need(ok, key):
    if not ok:
        raise ValueError(key)


def rows(folder, stem):
    path = folder / (stem + ".csv")
    if path.exists():
        fh = path.open(encoding="ascii", newline="")
    else:
        fh = gzip.open(str(path) + ".gz", "rt", encoding="ascii", newline="")
    with fh:
        yield from csv.DictReader(fh)


def save(path, data):
    with path.open("x", encoding="ascii", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(data[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(data)


def count(pos, neg, u, v, x, y, sign, order):
    """Match two output decisions independently to their desired IDs."""
    targets = [x, y] if sign > 0 else [y, x]
    pairs = [(pos, u), (neg, v)][::order]
    need(sign in (-1, 1) and order in (-1, 1) and x != y and len(pairs) == 2, "labels")
    leads = [z for _, z in pairs]
    binary = [x if score > 0 else y if score < 0 else None for score, _ in pairs]
    right = sum(k == tgt for k, tgt in zip(binary, targets, strict=True))
    top = sum(k == tgt for k, tgt in zip(leads, targets, strict=True))
    opposite = list(reversed(targets))
    tied = None in binary
    same = binary[0] == binary[1] and u == v
    odds = sign * (pairs[0][0] - pairs[1][0])
    return dict(
        pairs=1,
        hit=int(odds > 2e-7),
        tie=int(abs(odds) <= 2e-7),
        binary=right,
        both=int(right == 2),
        reverse=int(binary == opposite),
        leader=top,
        both_top=int(top == 2),
        top_reverse=int(leads == opposite),
        reversed_top=sum(k == tgt for k, tgt in zip(leads, opposite, strict=True)),
        binary_tie=int(tied),
        silent=int(same),
        silent_hit=int(same and odds > 2e-7),
    )


def continuous(folder):
    result = defaultdict(Counter)
    predictions = {
        (row["trial"], row["method"]): int(row["bit"])
        for row in rows(folder, "predictions")
    }
    labels = {row["trial"]: row for row in rows(folder, "labels")}
    need(len(labels) == 3072 and len(predictions) == 43008, "counts")
    for row in rows(folder, "output"):
        t = row["trial"]
        info = labels[t]
        arm = info["arm"]
        action = row["method"]
        sign = int(info["polarity"])
        if arm == "map":
            need(sign == int(info["m"]) * int(info["o"]), "map sign")
        z = count(
            float(row["lo_p"]),
            float(row["lo_n"]),
            int(row["top_p"]),
            int(row["top_n"]),
            int(info["X"]),
            int(info["Y"]),
            sign,
            1,
        )
        need(
            predictions.pop((t, action)) * sign == 2 * z["hit"] + z["tie"] - 1,
            "blind bit",
        )
        result[arm, action].update(z)
    need(not predictions and len(result) == 28, "all actions")
    out = []
    for row in rows(folder, "summary"):
        key = row["arm"], row["method"]
        acc = result.pop(key)
        need(acc["pairs"] == 1536, "trial count")
        for field in (
            "hit",
            "tie",
            "binary",
            "both",
            "reverse",
            "leader",
            "both_top",
            "silent",
            "silent_hit",
        ):
            need(acc[field] == int(row[field]), "continuous " + field)
        out.append(
            dict(
                marker="U" if folder.name == "marked" else "L",
                arm=key[0],
                method=key[1],
                **acc,
            )
        )
    need(not result, "methods")
    return out


def assignment(i):
    # Recreate the balanced dictionary assignment without reading the choices.
    def key(item):
        return hashlib.sha256(
            f"2026122705/07b/{i // 16}/truth/{item}".encode("ascii")
        ).digest()

    n = sorted(range(16), key=key)[i % 16]
    j = n // 2
    foil = min(
        [x for x in range(8) if x != j],
        key=lambda x: hashlib.sha256(
            f"2026122705/07b/{i}/foil/{x}".encode("ascii")
        ).digest(),
    )
    return j, 1 if n % 2 == 0 else -1, foil


def independent_choices(folder):
    # On a fixed pair, first align each endpoint separately, then take their difference.
    usable = {}
    for s in rows(folder, "solo"):
        lead = int(s["top_p"])
        usable[s["group"], int(s["j"])] = (
            lead == int(s["top_n"])
            and 2 <= lead <= 50276
            and float(s["gap_p"]) >= 0.1
            and float(s["gap_n"]) >= 0.1
            and float(s["js"]) <= 0.05
        )
    data = defaultdict(list)
    for row in rows(folder, "support"):
        key = (row["group"], row["style"], row["arm"], row["mode"], int(row["j"]))
        sign = int(row["polarity"])
        if row["arm"] == "map":
            need(sign == int(row["m"]) * int(row["o"]), "support map")
        data[key].append((float(row["pos"]) * sign, float(row["neg"]) * sign))
    picked = {}
    for s in rows(folder, "selected"):
        i, style, method = s["group"], s["style"], s["method"]
        expected = (0, 0, 1)
        if method != "blind":
            arm = "split" if method == "split" else "map"
            mode = "literal" if method == "literal" else "probe"
            variations = []
            for j in range(8):
                if method in ("near", "split") and not usable[i, j]:
                    continue
                observations = data[i, style, arm, mode, j]
                need(len(observations) == 16, "16 views")
                plus, minus = zip(*observations, strict=True)
                variations.append(((math.fsum(plus) - math.fsum(minus)) / 32, j))
            if variations:
                strongest, j = max(variations, key=lambda x: abs(x[0]))
                second = max([0.0] + [abs(v) for v, k in variations if k != j])
                if abs(strongest) - second > 1e-7:
                    expected = (1, j, 1 if strongest > 0 else -1)
        need(
            tuple(int(s[k]) for k in ("returned", "index", "direction")) == expected,
            "same selection",
        )
        picked[i, style, method] = expected
    return picked


def discrete(calibration, evaluation):
    inv = json.loads((HERE / "words/inventory.json").read_bytes())
    choices = independent_choices(calibration)
    summary = {}
    groups = {}
    for s in rows(evaluation, "groups"):
        groups[s["group"], s["style"], s["method"], s["arm"]] = s
    detail = defaultdict(Counter)
    tested = defaultdict(Counter)
    identities = defaultdict(set)
    for row in rows(evaluation, "test"):
        if row["arm"] != "map":
            continue
        i = row["group"]
        f = int(row["frame"])
        style = row["style"]
        idx = int(row["j"])
        offset = 16 * int(i) + 2 * f
        x, y = inv["answers"][offset : offset + 2]
        target, flip, foil = assignment(int(i))
        for method in ("near", "unmasked", "split", "literal", "blind", "oracle"):
            yes, j, orient = (
                (1, target, flip) if method == "oracle" else choices[i, style, method]
            )
            if j != idx:
                continue
            if method == "blind":
                outcome = "fixed"
            elif not yes:
                outcome = "fallback"
            elif j == target:
                outcome = "exact" if orient == flip else "reversed"
            elif j == foil:
                outcome = "foil"
            else:
                outcome = "absent"
            use = count(
                float(row["pos"]),
                float(row["neg"]),
                int(row["top_p"]),
                int(row["top_n"]),
                x,
                y,
                int(row["m"]) * int(row["o"]),
                orient,
            )
            tested[i, style, method].update(use)
            key = style, method, outcome
            detail[key].update(use)
            identities[key].add(i)
    for (i, style, method), acc in tested.items():
        ref = groups[i, style, method, "map"]
        need(acc["pairs"] == 16, "test lists")
        for field in (
            "binary",
            "both",
            "reverse",
            "leader",
            "both_top",
            "top_reverse",
            "reversed_top",
            "hit",
        ):
            k = {"leader": "top", "both_top": "top_both", "hit": "rank"}.get(
                field, field
            )
            need(acc[field] == int(ref[k]), "literal " + field)
        summary.setdefault((style, method), Counter()).update(acc)
    need(len(tested) == 96 * 6, "groups and methods")
    for s in rows(evaluation, "summary"):
        if s["arm"] != "map":
            continue
        key = s["style"], s["method"]
        acc = summary.pop(key)
        need(
            acc["binary"] == int(s["binary"]) and acc["leader"] == int(s["top"]),
            "summary",
        )
        need(len(identities[(*key, "exact")]) == int(s["exact"]), "exact selections")
    need(not summary, "summary coverage")
    return [
        dict(
            style=style,
            method=method,
            selection=reason,
            groups=len(identities[style, method, reason]),
            **acc,
        )
        for (style, method, reason), acc in sorted(detail.items())
    ]


def audit(out):
    save(
        out / "continuous.csv", continuous(HERE / "data") + continuous(HERE / "marked")
    )
    w = HERE / "words/data"
    save(out / "pilot.csv", discrete(w / "pilot", w / "pilot"))
    save(out / "applied.csv", discrete(w / "calibrate", w / "apply"))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    opt = cli.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    audit(opt.out)
