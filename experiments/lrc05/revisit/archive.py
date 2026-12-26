"""LRC-05 re-reading of LRC-00 and 00-B. Run the unchanged confirmation analysis."""

import contextlib
import csv
import hashlib
import itertools
import json
import lzma
import math
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "lrc00b"))
import analyze
import freeze
import gate

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
CONFIRM = EXP / "lrc00b/data/confirm/attempt-2"
CONTEXT = "6a95dca88ee10e9af8b1dfca3c6c45b57559d70c9e812dc9a86bfbab245b920c"
HEADER = "stage,family,sample,pair,a,b,recipe,lo,read_js_a,read_js_b,read_entropy,slot_js_a,slot_js_b,d_norm,ratio_c,move_norm,read_top,slot_top"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, records):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def unpack(out):
    original = CONFIRM / "tables.sha256"
    files = {
        path: h
        for h, path in (line.split() for line in original.read_text().splitlines())
    }
    require(files["data/confirm_context.csv"] == CONTEXT, "original digest")
    dest = out / "confirm_context.csv"
    with lzma.open(HERE / "context00b.csv.xz") as src, dest.open("xb") as dst:
        shutil.copyfileobj(src, dst)
    require(
        digest(dest) == CONTEXT and dest.stat().st_size == 60269321, "context bytes"
    )
    for name in ("confirm_checks.csv", "confirm_solo.csv", "confirm_meta.json"):
        src = CONFIRM / name
        require(digest(src) == files["data/" + name], name)
        shutil.copyfile(src, out / name)

    # The recovered file is a synthetic numeric panel. Check every non-numeric field too.
    n = Counter()
    with dest.open(encoding="ascii", newline="") as file:
        reader = csv.reader(file)
        require(next(reader) == HEADER.split(","), "context columns")
        for r in reader:
            require(
                len(r) == 18 and r[0] == "confirm" and r[1] in gate.FAMILIES,
                "context key",
            )
            require(all(x.isdecimal() for x in r[2:6] + r[-2:]), "IDs")
            require(all(math.isfinite(float(x)) for x in r[7:16]), "context measures")
            n[r[6]] += 1
    require(n == Counter({m: 32768 for m in gate.RUNS}), "recipe panel")


def recover():
    """Recover every frame and both transplant rules using the original code."""
    manifest = freeze.manifest(EXP / "lrc00b/confirm_ids.csv")
    pairs = {k: (str(a), str(b)) for k, (a, b) in enumerate(manifest)}
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        folder = Path("data")
        folder.mkdir()
        unpack(folder)
        rows = gate.frames(
            "confirm", json.loads((folder / "confirm_meta.json").read_bytes())
        )
        gate.save("confirm", rows)
        require(
            (folder / "confirm_frames.csv").read_bytes()
            == (CONFIRM / "confirm_frames.csv").read_bytes(),
            "frame table",
        )
        solo = analyze.solo_table("confirm", pairs)
        results = [analyze.analyse(rows, solo, rule) for rule in analyze.RULES]
        require(
            analyze.table(results).encode()
            == (CONFIRM / "confirm_transplants.csv").read_bytes(),
            "transplant table",
        )
    return rows, solo, results[0]


def solo_geometry():
    rows = gate.load(EXP / "lrc00/data/double.csv")
    result = {}
    pairs = []
    for condition in ("solo", "bos"):
        group = [
            r
            for r in rows
            if r["condition"] == condition and r["mode"] == "pc1" and float(r["t"]) == 1
        ]
        pairs.append([(r["pair"], r["a"], r["b"]) for r in group])
        ratios = [float(r["ratio"]) for r in group]
        result[condition] = dict(
            n=len(group),
            median_ratio=median(ratios),
            more_than_half=sum(x > 0.5 for x in ratios),
            JS_nearer_A=sum(float(r["js_a"]) < float(r["js_b"]) for r in group),
        )
    require(pairs[0] == pairs[1] and len(set(pairs[0])) == 256, "paired geometry")
    return result


def cancellation(rows, result):
    records = []
    for family, move in itertools.product(analyze.TARGET, ("pc1", "rest")):
        eligible = defaultdict(list)
        for r in rows:
            if r["family"] == family and r["valid"] and r["eligible"]:
                eligible[r["pair"]].append(gate.effect(r, move))
        valid = {i: values for i, values in eligible.items() if len(values) >= 5}
        require(
            all(
                median(v) == result["values"][i][family][move] for i, v in valid.items()
            ),
            "direction",
        )
        all_frames = list(itertools.chain.from_iterable(valid.values()))
        records.append(
            dict(
                family=family,
                move=move,
                pairs=len(valid),
                frames=len(all_frames),
                signed=median(median(v) for v in valid.values()),
                absolute_first=median(median(map(abs, v)) for v in valid.values()),
                abs_over_02=sum(abs(x) > 0.2 for x in all_frames),
            )
        )
    return records


def cases(result, hypothesis):
    require(
        not result["withheld"] and result["tasks"] == ["C", "K"], "withheld deletion"
    )
    tags = {
        (u["pair"], u["component"], end): u[hypothesis][end]
        for u in result["units"]
        for end in analyze.ENDS
    }
    require(len(tags) == 2048, "pair and component and endpoint")
    return {k for k, v in tags.items() if v == "case"}, sum(
        v in ("case", "candidate") for v in tags.values()
    )


def identifiers(c):
    return " ".join(f"{i}/{m}/{e}" for i, m, e in sorted(c))


def single_deletions(rows, solo, original):
    """Delete an on-target frame for every pair. Retain the five-frame minimum."""
    comparisons = []
    names = ("h1", "h2")
    reference = {h: cases(original, h)[0] for h in names}
    survivors = {h: set(c) for h, c in reference.items()}
    for family, sample in [(None, None), *itertools.product(analyze.TARGET, range(8))]:
        result = original
        if family is not None:
            kept = [r for r in rows if (r["family"], r["sample"]) != (family, sample)]
            require(len(kept) == 63 * 512, "one frame")
            result = analyze.analyse(kept, solo, "eligible")
        row = dict(
            family=family or "none",
            sample=sample,
            valid_families=" ".join(
                f["family"]
                for f in result["families"]
                if f["family"] in result["kept"][f["family"][0]]
            ),
        )
        for h in names:
            current, n = cases(result, h)
            row.update(
                {
                    h + "_candidates": n,
                    h + "_count": len(current),
                    h + "_IDs": identifiers(current),
                    h + "_lost": identifiers(reference[h] - current),
                    h + "_gained": identifiers(current - reference[h]),
                }
            )
            survivors[h] &= current
        comparisons.append(row)
    summary = {}
    for h in names:
        counts = [r[h + "_count"] for r in comparisons[1:]]
        summary[h] = dict(
            min=min(counts),
            max=max(counts),
            below_ten=sum(n < 10 for n in counts),
            survivors=identifiers(survivors[h]),
        )
    labels = Counter()
    for u in original["units"]:
        for end in analyze.ENDS:
            if u["h2"][end] == "case":
                labels["/".join(u["label"][end, t][0] for t in ("C", "K"))] += 1
    summary["h2_task_labels"] = dict(labels)
    return comparisons, summary


def run(out):
    rows, solo, original = recover()
    write(out / "magnitude00b.csv", cancellation(rows, original))
    deleted, summary = single_deletions(rows, solo, original)
    write(out / "deletions00b.csv", deleted)
    return {"geometry00": solo_geometry(), "frame_omissions00b": summary}
