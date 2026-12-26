"""Recompute signed, absolute and per-query readouts from earlier frozen experiments."""

import argparse
import csv
import gzip
import json
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import fmean

sys.path.insert(0, str(Path(__file__).resolve().parent))
import archive
from archive import EXP, require, write

THREE = EXP / "lrc03h/data"
FOUR = EXP / "lrc04/data"
FRAMES = tuple(range(22))
CELLS = tuple(product((1, 4), (1, 4), (0, 3), (0, 3)))
MODES = ("h2", "h7")
FAMILIES = ("byte", "word")


def records(path):
    with gzip.open(path / "readouts.csv.gz", "rt", encoding="ascii", newline="") as src:
        yield from csv.DictReader(src)


def js03():
    units = defaultdict(list)
    for row in records(THREE):
        if row["panel"] in ("near", "far") and row["query"].startswith("d"):
            units[row["panel"], int(row["frame"]) // 2].append(
                float(row["h7_js"]) - float(row["h2_js"])
            )
    require(
        len(units) == 44 and all(len(v) == 256 for v in units.values()), "03H counts"
    )
    return {
        p: sum(s * fmean(units[p, i]) > 0 for i in FRAMES)
        for p, s in [("near", 1), ("far", -1)]
    }


def endpoint_schedule():
    out = {}
    for exp, key in [("lrc03b", "mixed"), ("lrc04", "order")]:
        orders = [
            f[key]
            for f in json.loads((EXP / exp / "frames.json").read_bytes())["frames"]
        ]
        out[exp] = dict(
            n=len(orders), opposite_ends=sum((x[0] ^ x[-1]) == 3 for x in orders)
        )
    return out


def sign(r):
    # The null sign matches the original ordered d0:d4 through d3:d7 pairs.
    first = r["query"] in ("a", "d0", "d1", "d2", "d3")
    return int(r["mapping"]) * (1 if r["end"] == "p" else -1) * (1 if first else -1)


def measures(rows, mode):
    delta = [float(r["clean_lo"]) - float(r[mode + "_lo"]) for r in rows]
    signed = [sign(r) * d for r, d in zip(rows, delta, strict=True)]
    return dict(
        n=len(rows),
        down=sum(v > 0 for v in signed),
        same=sum(v == 0 for v in signed),
        E=fmean(signed) / 2,
        abs_change=fmean(map(abs, delta)),
        JS=fmean(float(r[mode + "_js"]) for r in rows),
    )


def load04():
    groups = defaultdict(list)
    for row in records(FOUR):
        cell = tuple(int(row[k]) for k in ("d", "q", "u", "v"))
        if cell in CELLS:
            source = "null" if row["query"].startswith("d") else "task"
            groups[row["family"], cell, int(row["frame"]), source].append(row)
    require(len(groups) == 2 * 16 * 22 * 2, "04 coverage")
    return groups


def summarize04():
    units = {}
    with (FOUR / "units.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            cell = tuple(int(r[k]) for k in ("d", "q", "u", "v"))
            if cell in CELLS and r["mode"] in MODES:
                units[r["family"], cell, int(r["frame"]), r["mode"]] = float(r["E"])
    require(len(units) == 2 * 16 * 22 * 2, "earlier units")
    groups = load04()
    by_frame = []
    placements = []
    counts = {}
    for family in FAMILIES:
        tally = defaultdict(int)
        for cell in CELLS:
            d, q, u, v = cell
            predicted, other = MODES if q == 4 else MODES[::-1]
            differences = {}
            metrics = {}
            for frame in FRAMES:
                for mode in MODES:
                    active = measures(groups[family, cell, frame, "task"], mode)
                    null = measures(groups[family, cell, frame, "null"], mode)
                    require((active["n"], null["n"]) == (16, 64), "per frame counts")
                    e = active["E"] - null["E"]
                    require(
                        abs(units[family, cell, frame, mode] - e) < 1e-12,
                        "04 signed contrast",
                    )
                    item = dict(
                        family=family,
                        d=d,
                        q=q,
                        u=u,
                        v=v,
                        frame=frame,
                        mode=mode,
                        E=e,
                        task_E=active["E"],
                        task_down=active["down"],
                        task_same=active["same"],
                        task_abs=active["abs_change"],
                        task_JS=active["JS"],
                        null_E=null["E"],
                        null_abs=null["abs_change"],
                        null_JS=null["JS"],
                    )
                    by_frame.append(item)
                    metrics[frame, mode] = item
                for field in ("null_JS", "null_abs", "task_JS", "task_abs", "E"):
                    change = (
                        metrics[frame, predicted][field] - metrics[frame, other][field]
                    )
                    tally[field + "_frames"] += int(change > 0)
                    differences.setdefault(field, []).append(change)
            for field, values in differences.items():
                tally[field + "_means"] += int(fmean(values) > 0)
            for mode in MODES:
                base = dict(
                    family=family,
                    d=d,
                    q=q,
                    u=u,
                    v=v,
                    mode=mode,
                    task_n=352,
                    null_n=1408,
                )
                for field in item:
                    if field in base or field == "frame":
                        continue
                    op = sum if field in ("task_down", "task_same") else fmean
                    base[field] = op(metrics[i, mode][field] for i in FRAMES)
                placements.append(base)
        counts[family] = dict(tally)
    return counts, by_frame, placements


def run(target):
    target.mkdir(parents=True, exist_ok=False)
    summary = archive.run(target)
    counts, rows, cells = summarize04()
    write(target / "units04.csv", rows)
    write(target / "queries04.csv", cells)
    summary.update(null_JS_03H=js03(), edge=endpoint_schedule(), aligned04=counts)
    (target / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("target", type=Path)
    print(json.dumps(run(p.parse_args().target.resolve()), indent=2))
