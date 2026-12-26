"""Show readout accuracy and per-key behavior separately. Optional Matplotlib 3.10.6."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

ROOT = Path(__file__).resolve().parent
INK = "#132e45"
DIM = "#4f6472"
LIGHT = "#e3ebee"
COLORS = ("#00776f", "#235b9b", "#aa512b", "#75519a")
MARKERS = ("o", "s", "^", "D")
D = (0, 1, 2, 4)


def read(name, **selectors):
    with (ROOT / "data" / (name + ".csv")).open(newline="") as fp:
        return {
            int(r["gap"]): r
            for r in csv.DictReader(fp)
            if r["task"] == "opposed"
            and r["mode"] == "keys"
            and all(r[k] == v for k, v in selectors.items())
        }


def main():
    s = read("summaries")
    c = read("precision", metric="confidence", subset="all")

    def rate(k):
        return [float(s[d][k]) / int(s[d]["pairs"]) for d in D]

    detection = [
        ("Candidate log odds", rate("correct_log")),
        ("Two-choice changes", rate("correct_choice")),
        ("Top-token changes", rate("correct_top")),
        ("Maximum log p", [float(c[d]["accuracy"]) for d in D]),
    ]
    behavior = [
        ("Both assignments in order", rate("B")),
        ("All four move toward target", rate("move")),
        ("All four after adjustment", rate("adjusted")),
        ("All eight choices correct", rate("eight")),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 6.45), facecolor="white")
    fig.subplots_adjust(left=0.077, right=0.965, top=0.75, bottom=0.346, wspace=0.27)
    fig.text(
        0.028,
        0.924,
        "Which pair of keys changed assignments?",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.028,
        0.86,
        "LRC-03C   /   Only the example keys change   /   Opposite mappings   /   1,408 comparisons per gap",
        fontsize=10.6,
        color=DIM,
    )
    for j, (ax, series, title) in enumerate(
        zip(
            axes,
            [detection, behavior],
            ["Identifying the changed pair", "Following the mapping"],
            strict=True,
        )
    ):
        ax.set_title(title, fontsize=12, weight="bold", loc="left", color=INK, pad=11)
        ax.set_ylim(-0.04, 1.04)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.set_xticks(D)
        ax.set_xlim(-0.16, 4.16)
        ax.tick_params(axis="both", colors=DIM, length=0, labelsize=10)
        ax.set_xlabel("Gap in tokens", fontsize=10, color=DIM, labelpad=6)
        ax.grid(axis="y", color=LIGHT, linewidth=0.8)
        ax.set_axisbelow(True)
        if j == 0:
            ax.axhline(0.5, linestyle=(0, (4, 4)), color=DIM, linewidth=1, zorder=1)
        for sp in ax.spines.values():
            sp.set_visible(False)
        for i, (name, values) in enumerate(series):
            ax.plot(
                D,
                values,
                color=COLORS[i],
                marker=MARKERS[i],
                ms=6,
                lw=2,
                markerfacecolor="white" if i % 2 else COLORS[i],
                markeredgewidth=1.5,
                zorder=5 - i,
            )
            y = -0.315 - 0.098 * i
            ax.plot(
                [0.017, 0.082],
                [y, y],
                color=COLORS[i],
                lw=2,
                transform=ax.transAxes,
                clip_on=False,
            )
            ax.plot(
                [0.0485],
                [y],
                color=COLORS[i],
                marker=MARKERS[i],
                ms=5,
                transform=ax.transAxes,
                clip_on=False,
            )
            ax.text(
                0.115,
                y,
                name,
                color=INK,
                fontsize=10.1,
                va="center",
                transform=ax.transAxes,
            )
            ax.text(
                0.985,
                y,
                f"{values[-1]:.1%}",
                color=INK,
                fontsize=10.1,
                weight="bold",
                ha="right",
                va="center",
                transform=ax.transAxes,
            )
        ax.text(
            0.985,
            -0.219,
            "At 4 tokens",
            color=DIM,
            fontsize=9.4,
            ha="right",
            va="center",
            transform=ax.transAxes,
        )
    fig.text(
        0.028,
        0.033,
        "Ties count half in identification. Adjustment subtracts the mean change in the pair whose mapping stayed fixed.",
        fontsize=9.6,
        color=DIM,
    )
    fig.savefig(ROOT / "matched.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
