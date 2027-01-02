"""Plot previous exceptions and unselected 65-point profiles with Matplotlib 3.10.6."""

import argparse
import csv
import gzip
from collections import defaultdict
from itertools import pairwise
from pathlib import Path
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
LIMIT = 65536
GRID = range(0, LIMIT + 1, 1024)
TEAL = "#006c63"
GOLD = "#eba94f"
GRAY = "#e2eaf0"
INK = "#133045"
BLUE = "#255794"
ORANGE = "#b54917"
MUTED = "#496478"
BORDER = "#dce6eb"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        **{"axes.spines." + k: False for k in ("top", "right", "left", "bottom")},
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.titlecolor": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "axes.axisbelow": True,
        "savefig.dpi": 165,
    }
)


def read(data, table):
    file = data / (table + ".csv")
    stream = (
        file.open(encoding="ascii", newline="")
        if file.is_file()
        else gzip.open(str(file) + ".gz", "rt", encoding="ascii", newline="")
    )
    with stream as fp:
        yield from csv.DictReader(fp)


def note(fig, x, y, msg, size=10, color=MUTED, bold=False, align="left"):
    fig.text(
        x,
        y,
        msg,
        ha=align,
        va="center",
        color=color,
        size=size,
        weight="bold" if bold else "regular",
    )


def finish(fig, out, name):
    with (out / (name + ".png")).open("xb") as fp:
        fig.savefig(
            fp,
            format="png",
            metadata={"Software": "Matplotlib " + matplotlib.__version__},
        )
    plt.close(fig)


def spans(trial, events):
    """Treat adjacent measurements as separated at the half tick for rendering."""
    codes = [trial["binary"][0], trial["leader"][0]]
    current = tuple(map(int, codes))
    cuts = [(0, current)]
    if len(events) != int(trial["brackets"]):
        raise ValueError("missing event")
    for pos, (a, b, c, d) in sorted(events.items()):
        if current != (a, c) or c > a or d > b:
            raise ValueError("bad success sequence")
        current = (b, d)
        if current == cuts[-1][1]:
            continue
        cuts.append(((pos + 0.5) / LIMIT, current))
        for j, flag in enumerate(current):
            if codes[j][-1] != str(flag):
                codes[j] += str(flag)
    if codes != [trial["binary"], trial["leader"]]:
        raise ValueError("mismatch in rendered changes")
    cuts.append((1, current))
    for (x, (a, b)), (y, _) in pairwise(cuts):
        yield (x, y - x, TEAL if b else GOLD if a else GRAY)


def crossings(labels, data, out):
    paths = {
        "AB": ("A → B", "Widen"),
        "AC": ("A → C", "Move midpoint"),
        "BD": ("B → D", "Move after widening"),
        "CD": ("C → D", "Widen after moving"),
        "arc": ("A → D", "Keep radius fixed"),
    }
    cases = {
        r["trial"]: r["focus"]
        for r in read(labels, "labels")
        if r["focus"] in ("D", "B")
    }
    table = {
        (r["trial"], r["path"]): r
        for r in read(data, "trials")
        if r["trial"] in cases and r["path"] in paths
    }
    events = defaultdict(dict)
    for r in read(data, "events"):
        key = r["trial"], r["path"]
        if key not in table:
            continue
        pos = int(r["left"])
        change = tuple(int(r[k]) for k in ("pass0", "pass1", "lead0", "lead1"))
        if events[key].setdefault(pos, change) != change:
            raise ValueError("side mismatch")

    def ordered(code, field):
        return sorted(
            [n for n in cases if cases[n] == code],
            key=lambda n: (int(table[n, "BD"][field]), int(n)),
        )

    group1 = ordered("D", "first_leader")
    group2 = ordered("B", "leave_leader")
    if len(group1) != 42 or len(group2) != 8:
        raise ValueError("08 frame")
    for n, code in cases.items():
        required = ("01", "10")[code == "B"]
        seq = table[n, "BD"]["leader"]
        if seq[0] + seq[-1] != required:
            raise ValueError("08 corners")
    ids = group1 + group2
    ix = [i + (2 if i >= 42 else 0) for i in range(len(ids))]
    fig, axes = plt.subplots(1, 5, figsize=(12, 13.4))
    fig.subplots_adjust(left=0.094, right=0.97, top=0.835, bottom=0.092, wspace=0.10)
    note(
        fig,
        0.042,
        0.97,
        "Where two correct answers appear and disappear",
        19,
        INK,
        True,
    )
    note(
        fig,
        0.042,
        0.94,
        "The same 50 pairs from the earlier four corners, tracked on five paths. Each strip runs from start to finish.",
    )
    fig.legend(
        handles=[
            Patch(facecolor=c, label=s)
            for c, s in [
                (TEAL, "Both targets rank first across all IDs"),
                (GOLD, "Both correct only in the two-way choice"),
                (GRAY, "At least one two-way choice fails"),
            ]
        ],
        ncol=3,
        loc="center left",
        bbox_to_anchor=(0.033, 0.91),
        columnspacing=2,
        fontsize=9.6,
        handlelength=1.5,
    )
    for col, (ax, (path, (title, sub))) in enumerate(
        zip(axes, paths.items(), strict=True)
    ):
        ax.set_xlim(0, 1)
        ax.set_ylim(51.55, -0.55)
        ax.set_xticks([0, 0.5, 1], ["0", "½", "1"])
        ax.tick_params(pad=5, labelsize=9.5)
        ax.set_yticks(ix, ids if col == 0 else [])
        ax.set_title(title, fontsize=13, pad=23)
        ax.text(
            0, 1.010, sub, color=MUTED, transform=ax.transAxes, fontsize=10, va="bottom"
        )
        for row, n in zip(ix, ids, strict=True):
            for start, width, color in spans(table[n, path], events[n, path]):
                ax.add_patch(
                    Rectangle((start, row - 0.42), width, 0.84, facecolor=color, lw=0)
                )
        for x in (0.25, 0.5, 0.75):
            for lo, hi in [(-0.42, 41.42), (43.58, 51.42)]:
                ax.plot(
                    (x, x),
                    (lo, hi),
                    color=INK,
                    alpha=0.25,
                    lw=0.6,
                    ls=(0, (2, 4)),
                    zorder=4,
                )
        if col == 0:
            ax.text(
                -0.1,
                1.010,
                "Trial",
                fontsize=9.5,
                color=MUTED,
                ha="right",
                transform=ax.transAxes,
                va="bottom",
            )
            for label in ax.get_yticklabels():
                if label.get_text() == "4346":
                    label.set_fontweight("bold")
                    label.set_color(TEAL)
            ax.text(
                -0.31,
                42.5,
                "B only    /    8",
                va="center",
                color=INK,
                weight="bold",
                fontsize=9.5,
            )
        if col == 2:
            ax.text(
                0,
                42.5,
                "Ordered by first loss on B → D",
                va="center",
                color=MUTED,
                fontsize=9.5,
            )
    note(fig, 0.041, 0.892, "D only    /    42", 9.5, INK, True)
    note(fig, 0.458, 0.892, "Ordered by first success on B → D", 9.5)
    note(
        fig,
        0.042,
        0.053,
        "Selection uses the all-ID winners at A, B, C and D in the earlier 807-pair group. Only the original short examples are shown.",
        9.3,
    )
    note(
        fig,
        0.042,
        0.033,
        "Cuts are centered between adjacent measured ticks. Very short runs may be invisible here. The viewer preserves every detected change.",
        9.3,
    )
    finish(fig, out, "crossings")


def alignment(raw, data):
    by_id = {r["trial"]: r["style"] for r in read(raw, "labels")}

    def entries(path):
        for r in read(raw, path):
            k = int(r["tick"])
            if k in GRID:
                yield (r["trial"], k), (r["top_p"], r["top_n"])

    counts = defaultdict(lambda: [0, 0, 0])
    for (x, a), (y, b), (z, c) in zip(
        *(entries(p) for p in ("AB", "CD", "ray")), strict=True
    ):
        if not (x == y == z):
            raise ValueError("unpaired geometry")
        n, k = x
        v = counts[by_id[n], k]
        v[0] += 2
        for p, q, r in zip(a, b, c, strict=True):
            v[1] += int(p != q)
            v[2] += int(p != r)
    for r in read(data, "comparisons"):
        if r["metric"] != "leader":
            continue
        totals = [
            sum(col) for col in zip(*(counts[r["style"], k] for k in GRID), strict=True)
        ]
        if totals != [
            int(r[key]) for key in ("queries", "distance_miss", "angle_miss")
        ]:
            raise ValueError("alignment")
    return counts


def profiles(raw, data, out):
    curves = alignment(raw, data)

    def rate(r):
        return int(r["both_top"]) / int(r["pairs"])

    prof = {
        (r["style"], r["path"], int(r["tick"])): rate(r) for r in read(data, "profile")
    }
    groups = [
        ("short", "Short", 1536),
        ("fresh", "Fresh", 1536),
        ("hold", "Hold", 768),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(12, 8.5))
    fig.subplots_adjust(
        left=0.112, right=0.969, top=0.75, bottom=0.15, hspace=0.32, wspace=0.31
    )
    note(fig, 0.04, 0.953, "What makes the outputs change?", 19, INK, True)
    note(
        fig,
        0.04,
        0.906,
        "The 65 shared positions on each path, including the 19 groups without an estimated direction. Every pair has equal weight within a row.",
    )
    y0 = math.asin(1 / 64) * 180 / math.pi
    columns = [
        (
            "Winner mismatch",
            "Individual queries",
            ("Same distance", "Same angle"),
            "Progress along AB",
            [0, 0.25, 0.5, 0.75, 1],
            lambda t: t,
        ),
        (
            "Both winners correct",
            "Fixed distance and midpoint",
            ("Toward key", "Sham"),
            "Rotation φ (degrees)",
            [-90, -45, 0, 45, 90],
            lambda t: 180 * (t - 0.5),
        ),
        (
            "Both winners correct",
            "Fixed radius",
            ("Read", "Turn", "Split"),
            "Half-angle (degrees)",
            [1, 15, 30, 45],
            lambda t: y0 + t * (45 - y0),
        ),
    ]
    limits = []
    for j in range(3):
        if j == 0:
            hi = max(max(a, b) / n for n, a, b in curves.values())
            step = 0.02 if hi <= 0.12 else 0.05 if hi <= 0.30 else 0.2
        else:
            methods = ("aim", "sham") if j == 1 else ("arc", "turn", "split")
            hi = max(v for (s, m, k), v in prof.items() if m in methods)
            step = 0.1 if hi <= 0.50 else 0.2
        limits.append(min(1, step * max(2, math.ceil((hi + 0.002) / step))))
    for i, (style, name, n) in enumerate(groups):
        y = axes[i, 0].get_position()
        note(fig, 0.033, (y.y0 + y.y1) / 2 + 0.013, name, 9, INK, True, align="center")
        note(fig, 0.033, (y.y0 + y.y1) / 2 - 0.012, f"{n:,}", 9, align="center")
        for j, (title, subtitle, keys, xlabel, ticks, coord) in enumerate(columns):
            ax = axes[i, j]
            pos = ax.get_position()
            if i == 0:
                note(fig, pos.x0, 0.85, title, 13, INK, True)
                note(fig, pos.x0, 0.818, subtitle, 10)
            ax.set_ylim(0, limits[j])
            ax.set_yticks([limits[j] * v / 4 for v in range(5)])
            ax.yaxis.set_major_formatter(
                PercentFormatter(1, decimals=1 if round(limits[j] * 25, 8) % 1 else 0)
            )
            ax.grid(axis="y", color=BORDER, lw=0.8)
            ax.set_xlim(coord(0), coord(1))
            ax.set_xticks(ticks)
            if j == 0:
                ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            if j == 1:
                for x in (-45, 45):
                    ax.axvline(x, color=MUTED, lw=0.85, ls=(0, (2, 4)), alpha=0.65)
            if i == 2:
                ax.set_xlabel(xlabel, labelpad=7)
            ax.tick_params(pad=5, labelsize=9)
            x = [coord(k / LIMIT) for k in GRID]
            for a, key in enumerate(keys):
                if j == 0:
                    y = [curves[style, k][a + 1] / curves[style, k][0] for k in GRID]
                else:
                    path = (("aim", "sham") if j == 1 else ("arc", "turn", "split"))[a]
                    y = [prof[style, path, k] for k in GRID]
                ax.plot(
                    x,
                    y,
                    color=[TEAL, ORANGE, BLUE][a],
                    lw=2,
                    ls=["-", "--", ":"][a],
                    label=key,
                    clip_on=False,
                )
            if i == 0:
                ax.legend(
                    loc="lower left",
                    bbox_to_anchor=(0, 1.025),
                    ncol=len(keys),
                    fontsize=8.9,
                    handlelength=1.8,
                    borderaxespad=0,
                    columnspacing=0.8,
                    handletextpad=0.45,
                )
    note(
        fig,
        0.04,
        0.051,
        "Left compares AB with CD or ray on the same query. Center varies alignment with the demonstrated key or a matched control direction.",
        9.3,
    )
    note(
        fig,
        0.04,
        0.028,
        "Right uses the estimated direction, a 90° turn or disrupted examples. Row counts are pairs. Inference uses 96 groups, shared across all rows.",
        9.3,
    )
    finish(fig, out, "profiles")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    opt = cli.parse_args()
    opt.out.mkdir(exist_ok=True, parents=True)
    data = HERE / "data"
    crossings(data, data, opt.out)
    profiles(data, data, opt.out)
