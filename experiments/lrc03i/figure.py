"""Plot the signed intervention effect. Optional Matplotlib 3.10.6."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
INK = "#132e45"
DIM = "#4f6472"
LIGHT = "#e3ebee"
TITLES = (
    ("fragment", "One spacer · character fragment"),
    ("ascii", "One spacer · ASCII"),
    ("pair1", "Mixed order · one spacer"),
    ("pair4", "Mixed order · four spacers"),
)
COLORS = ("#2c5a9e", "#00776f", "#b1552b")
MARKERS = ("o", "s", "^")


def main():
    with (ROOT / "data/effects.csv").open(newline="") as fp:
        data = {
            (r["panel"], int(r["block"]), r["metric"]): r for r in csv.DictReader(fp)
        }
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.5), facecolor="white")
    fig.subplots_adjust(
        left=0.085, right=0.97, top=0.774, bottom=0.15, wspace=0.24, hspace=0.46
    )
    fig.text(
        0.028,
        0.941,
        "How much changes when one position is exchanged?",
        fontsize=18.5,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.028,
        0.897,
        "LRC-03I   /   Half the drop in the assignment contrast, in nats   /   95% resampling intervals",
        fontsize=10.6,
        color=DIM,
    )
    labels = ("Key", "Spacer group", "Last token")
    icons = [
        Line2D([], [], marker=m, color=c, lw=2.2, ms=6)
        for m, c in zip(MARKERS, COLORS, strict=True)
    ]
    icons.append(Line2D([], [], color=DIM, linestyle=(0, (4, 4)), lw=1.2))
    fig.legend(
        icons,
        (*labels, "Full reversal"),
        loc="center left",
        bbox_to_anchor=(0.021, 0.847),
        frameon=False,
        ncol=4,
        fontsize=11,
        labelcolor=INK,
    )
    ranges = []
    for panel, _ in TITLES:
        intervals = [
            r
            for (p, _, name), r in data.items()
            if p == panel and name in ("E_K", "E_G", "E_T")
        ]
        ranges.append(
            (
                min(0, min(float(r["low"]) for r in intervals)),
                max(float(r["high"]) for r in intervals),
            )
        )
    shared = (min(r[0] for r in ranges[:3]), max(r[1] for r in ranges[:3]))
    for j, (ax, (panel, title)) in enumerate(zip(axes.flat, TITLES, strict=True)):
        ref = float(data[panel, 3, "J_clean"]["estimate"])
        ax.set_title(title, fontsize=12, weight="bold", loc="left", color=INK, pad=9)
        ax.axhline(ref, color=DIM, linestyle=(0, (4, 4)), lw=1.1, zorder=1)
        ax.axhline(0, color="#7e919d", lw=0.9, zorder=1)
        for i, key in enumerate(("E_K", "E_G", "E_T")):
            points = [data[panel, b, key] for b in range(1, 6)]
            values = [float(r["estimate"]) for r in points]
            errors = [
                [abs(float(r[end]) - v) for r, v in zip(points, values, strict=True)]
                for end in ("low", "high")
            ]
            ax.errorbar(
                [v + (i - 1) * 0.056 for v in range(1, 6)],
                values,
                yerr=errors,
                color=COLORS[i],
                marker=MARKERS[i],
                ms=5,
                lw=1.9,
                elinewidth=1.3,
                capsize=3,
                zorder=3,
            )
        low, high = shared if j < 3 else ranges[-1]
        high = max(high, ref)
        pad = (high - low) * 0.085
        ax.set_ylim(low - pad, high + pad)
        ax.set_xlim(0.7, 5.3)
        ax.set_xticks(range(1, 6))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color=LIGHT, linewidth=0.7)
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.tick_params(axis="both", colors=DIM, length=0, labelsize=10)
        if j >= 2:
            ax.set_xlabel("After block", color=DIM, fontsize=10, labelpad=5)
    fig.text(
        0.028,
        0.035,
        "Top row uses ID 212. Bottom row excludes it. The four-spacer panel has its own vertical scale.",
        fontsize=10,
        color=DIM,
    )
    fig.savefig(ROOT / "swaps.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
