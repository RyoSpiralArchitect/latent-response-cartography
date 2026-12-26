"""Standard-library scoring for LRC-02. Needs the manifest and raw readouts only."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

sys.path.insert(0, str(Path(__file__).resolve().parent))
import panel as p
from panel import require


def read_one(row, expected, x, y, js_expected):
    require(
        len(row) == len(p.COLUMNS) and row[:6] == list(map(str, expected)),
        f"missing or unexpected row at {expected}",
    )
    lo, lx, ly = map(float, row[6:9])
    rx, ry, top = map(int, row[9:12])
    lp = float(row[12])
    require(
        all(map(math.isfinite, (lo, lx, ly, lp))) and abs(lx - ly - lo) < 1e-9,
        "nonfinite or inconsistent log odds",
    )
    require(
        -math.log(50304) - 1e-10 <= lp <= 1e-12 and max(lx, ly) <= lp + 1e-10,
        "invalid probability",
    )
    require(
        1 <= rx <= 50304 and 1 <= ry <= 50304 and -1 <= top < 50304,
        "invalid rank or winner",
    )
    require((lo > 0) == (rx < ry) and (lo < 0) == (rx > ry), "rank disagreement")
    for t, rank, value in ((x, rx, lx), (y, ry, ly)):
        if rank == 1:
            require(top in (t, -1) and abs(value - lp) < 1e-10, "top disagreement")
        else:
            require(top != t, "invalid top")
    js = float(row[13]) if row[13] else None
    require(
        (js is not None) == js_expected
        and (js is None or 0 <= js <= math.log(2) + 1e-12),
        "invalid JS",
    )
    return dict(lo=lo, logpx=lx, logpy=ly, rankx=rx, ranky=ry, top=top, js=js)


def read(folder, plan):
    meta = json.loads((folder / "run.json").read_bytes())
    for k, v in dict(
        weights_sha256=p.MODEL,
        panel_sha256=p.PANEL,
        inputs_sha256=p.INPUTS,
        tokenizer_sha256=p.TOKENIZER,
        lock_sha256=p.LOCK,
        rows=p.ROWS,
        step=143000,
        threads=8,
        device="cpu",
        dtype="float64",
    ).items():
        require(meta[k] == v, "run metadata " + k)
    raw = folder / "readouts.csv"
    zipped = folder / "readouts.csv.gz"
    require(raw.is_file() != zipped.is_file(), "need exactly one raw table")
    content = (
        raw.read_bytes() if raw.is_file() else gzip.decompress(zipped.read_bytes())
    )
    require(
        hashlib.sha256(content).hexdigest() == meta["readouts_sha256"],
        "readouts digest",
    )
    source = csv.reader(io.StringIO(content.decode("ascii")), strict=True)
    require(tuple(next(source)) == p.COLUMNS, "header")
    h = hashlib.sha256()
    cells = {}
    for x, y, rows in p.batches(plan):
        p.inputs_hash(rows, h)
        for start in range(0, len(rows), 10):
            key = rows[start][0][:-1]
            require(key not in cells, "redundant cell")
            q = [
                read_one(next(source, []), expected, x, y, start >= 40)
                for expected, _ in rows[start : start + 10]
            ]
            cells[key] = cell(q, x, y, *key[-2:])
    require(
        next(source, None) is None and len(cells) * 10 == p.ROWS,
        "extra rows or coverage",
    )
    require(h.hexdigest() == p.INPUTS, "layout digest")
    return cells


def cell(q, x, y, m, o):
    """Orient only after reading X minus Y. D is never used for raw success."""
    require(len(q) == 10 and (m, o) in p.CELLS, "cell dimensions")
    a, b = q[:2]
    A, B = a["lo"], b["lo"]
    ds = [r["lo"] for r in q[2:]]
    center = median(ds)
    target_a, target_b = (x, y)[::m]
    s = m * (A - B) / 2
    h = (A + B) / 2
    raw = int(m * A > 0 and -m * B > 0)
    top_a = a["top"] == target_a
    top_b = b["top"] == target_b
    require(not (top_a and top_b) or raw, "top implies raw")
    item = dict(
        A=A,
        B=B,
        h=h,
        abs_h=abs(h),
        s=s,
        sham=m * (mean(ds[:4]) - mean(ds[4:])) / 2,
        raw=raw,
        strong=int(min(m * A, -m * B) >= 1),
        relative=int(m * (A - center) > 0 and -m * (B - center) > 0),
        reverse=int(m * A < 0 and -m * B < 0),
        both_x=int(min(A, B) > 0),
        both_y=int(max(A, B) < 0),
        positive=int(s > 0),
        tie=int(A == 0 or B == 0),
        center=center,
        sham_hits=sum(
            m * u > 0 and -m * v > 0 for u, v in zip(ds[:4], ds[4:], strict=True)
        ),
        top_hits=int(top_a) + int(top_b),
        top_both=int(top_a and top_b),
        winners=(a["top"], b["top"]),
        js=(a["js"], b["js"]),
    )
    for k in ("logpx", "logpy", "rankx", "ranky"):
        item[k] = median(r[k] for r in q[2:])
    return item


def block(rows):
    require(len(rows) == 4 and set(rows) == set(p.CELLS), "incomplete factorial")
    t = mean(r["s"] for r in rows.values())
    t0 = mean(r["sham"] for r in rows.values())
    for (m, o), r in rows.items():
        r.update(
            T=t,
            T0=t0,
            adjusted=t - t0,
            both_maps=r["raw"] * rows[-m, o]["raw"],
            all_four=int(all(v["raw"] for v in rows.values())),
        )


def change(a, b, focus):
    gain = int(b["raw"] > a["raw"])
    loss = int(a["raw"] > b["raw"])
    pre = int(a["s"] > 0 and a["adjusted"] > 0)
    at_risk = pre * (1 - a["raw"])
    return dict(
        gain=gain,
        loss=loss,
        kept=a["raw"] * b["raw"],
        neither=(1 - a["raw"]) * (1 - b["raw"]),
        direction_before=pre,
        eligible=at_risk,
        tracked_gain=gain * pre,
        wide_gain=gain * pre * int(a["s"] >= 1),
        center_sufficient=gain * int(a["s"] > abs(b["h"])),
        spread_sufficient=gain * int(b["s"] > abs(a["h"])),
        dominance_swap=a["both_x"] * b["both_y"] + a["both_y"] * b["both_x"],
        top_gain=(1 - a["top_both"]) * b["top_both"],
        top_loss=a["top_both"] * (1 - b["top_both"]),
        top_changed=sum(
            u != v for u, v in zip(a["winners"], b["winners"], strict=True)
        ),
        delta_raw=gain - loss,
        delta_controlled=gain - loss - (b["sham_hits"] - a["sham_hits"]) / 4,
        net_tracked=gain * pre - loss,
        delta_maps=b["both_maps"] - a["both_maps"],
        delta_adjusted=b["adjusted"] - a["adjusted"],
        before_adjusted=a["adjusted"],
        after_adjusted=b["adjusted"],
        delta_D_logp=b["logp" + focus] - a["logp" + focus],
        delta_D_other=b["logp" + ("y" if focus == "x" else "x")]
        - a["logp" + ("y" if focus == "x" else "x")],
        delta_abs_h=b["abs_h"] - a["abs_h"],
        delta_s=b["s"] - a["s"],
    )


# All six lower limits must be strictly positive for the single decision.
PRIMARY = (
    "delta_D_logp",
    "before_adjusted",
    "after_adjusted",
    "delta_raw",
    "delta_controlled",
    "net_tracked",
)
DESCRIPTIVE = (
    "delta_maps",
    "delta_adjusted",
    "delta_abs_h",
    "delta_s",
    "delta_D_other",
)


def decision(groups):
    require(
        len(groups) == 11 and all(len(g) == p.REPS * 2 * 2 * 4 for g in groups),
        "quartet coverage",
    )
    summaries = [
        dict(
            quartet=i,
            cells=len(group),
            **{k: mean(r[k] for r in group) for k in PRIMARY + DESCRIPTIVE},
        )
        for i, group in enumerate(groups)
    ]
    rng = random.Random(2102)
    draws = [rng.choices(range(11), k=11) for _ in range(20000)]
    results = {}
    for k in PRIMARY + DESCRIPTIVE:
        values = [r[k] for r in summaries]
        bs = sorted(math.fsum(values[j] for j in idx) / 11 for idx in draws)
        results[k] = dict(
            mean=mean(values),
            ci95=[bs[499], bs[19499]],
            positive=sum(v > 0 for v in values),
            loo_min=min(mean(values[:i] + values[i + 1 :]) for i in range(11)),
            loo_max=max(mean(values[:i] + values[i + 1 :]) for i in range(11)),
        )
    failed = [k for k in PRIMARY if results[k]["ci95"][0] <= 0]
    return summaries, dict(
        quartets=11,
        cells=2112,
        primary=list(PRIMARY),
        support=not failed,
        failed=failed,
        metrics=results,
    )


def arm_summary(name, tag, items):
    result = dict(panel=name, arm=tag, cells=len(items), blocks=len(items) // 4)
    for k in (
        "raw",
        "strong",
        "relative",
        "reverse",
        "both_x",
        "both_y",
        "positive",
        "tie",
        "sham_hits",
        "top_both",
        "top_hits",
    ):
        result[k] = sum(r[k] for r in items)
    result["both_maps"] = sum(r["both_maps"] for r in items) // 2
    result["all_four"] = sum(r["all_four"] for r in items) // 4
    result["positive_blocks"] = sum(r["adjusted"] > 0 for r in items) // 4
    for k in (
        "T",
        "T0",
        "adjusted",
        "s",
        "h",
        "abs_h",
        "center",
        "logpx",
        "logpy",
        "rankx",
        "ranky",
    ):
        result["med_" + k] = median(r[k] for r in items)
    result["avg_adjusted"] = mean(r["adjusted"] for r in items)
    js = [v for r in items for v in r["js"] if v is not None]
    result["med_js"] = median(js) if js else None
    return result


def transition_summary(name, tag, items):
    result = dict(panel=name, comparison=tag, cells=len(items))
    for k in items[0]:
        if k in PRIMARY + DESCRIPTIVE:
            result["avg_" + k] = mean(r[k] for r in items)
        else:
            result[k] = sum(r[k] for r in items)
    for k in (
        "delta_D_logp",
        "delta_D_other",
        "delta_abs_h",
        "delta_s",
        "delta_adjusted",
    ):
        result["med_" + k] = median(r[k] for r in items)
    return result


def save(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def score(folder, out):
    plan = p.manifest()
    cells = read(folder, plan)
    arms = defaultdict(list)
    transitions = defaultdict(list)
    groups = [[] for _ in plan["groups"]]
    for k, name, x, y, layout in p.panels(plan):
        main = name in p.PAIRS
        panel = "bytes" if main else name
        by_arm = {}
        for tag in layout:
            rows = {mo: cells.pop((k, name, tag, *mo)) for mo in p.CELLS}
            block(rows)
            by_arm[tag] = rows
            label = tag[:-2] if main and tag.endswith(("_x", "_y")) else tag
            arms[panel, label].extend(rows.values())
        if main:
            compares = []
            for w in ("x", "y"):
                compares.extend(
                    [
                        ("primary", "merge_" + w, "both_" + w, w),
                        ("all", "all_merge_" + w, "all_both_" + w, w),
                        ("ascii_to_both", "ascii", "both_" + w, w),
                        ("both_to_same", "both_" + w, "same", w),
                    ]
                )
            compares.append(("ascii_to_same", "ascii", "same", "x"))
        else:
            compares = [
                (a + "_to_" + b, a, b, "x")
                for a, b in (
                    ("aa", "au"),
                    ("ua", "uu"),
                    ("ua", "uv"),
                    ("aa", "ab"),
                    ("uv", "uu"),
                    ("aa", "uu"),
                    ("direct", "uu"),
                )
            ]
        for tag, left, right, w in compares:
            for mo in p.CELLS:
                diff = change(by_arm[left][mo], by_arm[right][mo], w)
                transitions[panel, tag].append(diff)
                if tag == "primary":
                    groups[k // p.REPS].append(diff)
    require(not cells, "unexpected cells")
    q, result = decision(groups)
    out.mkdir(parents=True, exist_ok=False)
    save(out / "arms.csv", [arm_summary(*key, items) for key, items in arms.items()])
    save(
        out / "transitions.csv",
        [transition_summary(*key, items) for key, items in transitions.items()],
    )
    save(out / "quartets.csv", q)
    (out / "decision.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("input", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    print(json.dumps(score(args.input, args.out), indent=2))
