"""Plot measured conditions and simultaneous intervals with Matplotlib 3.10.6."""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator, PercentFormatter

HERE = Path(__file__).resolve().parent
BLUE = "#205782"
TEAL = "#007562"
ORANGE = "#ac4b25"
INK = "#152d40"
MUTED = "#45606f"
GRID = "#dce6eb"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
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
    }
)


def read(src, name):
    with (src / name).open(encoding="ascii", newline="") as fp:
        return list(csv.DictReader(fp))


def label(fig, x, y, s, size=10, color=MUTED, strong=False):
    fig.text(
        x,
        y,
        s,
        ha="left",
        va="center",
        color=color,
        size=size,
        weight="bold" if strong else "regular",
    )


def profile(ax, rows, title, bounds):
    ax.set_title(title, fontsize=12)
    ax.set_ylim(*bounds)
    ax.set_xlim(-0.045, 1.52)
    ax.set_xticks([1 / 32, 0.25, 0.5, 1, math.sqrt(2)], ["1/32", "¼", "½", "1", "√2"])
    ax.yaxis.set_major_locator(MultipleLocator(5))
    ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.axhline(50, color=MUTED, linewidth=0.8, ls=(0, (3, 3)))
    for outer, ink, marker, line in ((True, BLUE, "o", "-"), (False, TEAL, "s", "--")):
        selected = sorted(
            (r for r in rows if (float(r["midpoint"]) > 0.9) == outer),
            key=lambda r: float(r["distance"]),
        )
        if len(selected) != 5:
            raise ValueError("unmatched points")
        xs = [float(r["distance"]) for r in selected]
        ys = [100 * float(r["estimate"]) for r in selected]
        ax.plot(
            xs,
            ys,
            marker=marker,
            ms=5.8,
            color=ink,
            linestyle=line,
            lw=2.1,
            markeredgewidth=0,
        )
        # Offset only the labels, never the measurements.
        for j, name in ((0, "A" if outer else "C"), (-1, "B" if outer else "D")):
            ax.annotate(
                name,
                (xs[j], ys[j]),
                xytext=(-8 if j == 0 else 8, -9 if outer else 10),
                textcoords="offset points",
                ha="center",
                va="center",
                color=ink,
                weight="bold",
                size=10,
            )
    ax.set_xlabel("Distance between queries / R", labelpad=7)


def forest(ax, rows):
    labels = [
        ("distance_outer", "Widen at original midpoint    B − A"),
        ("distance_inner", "Widen at shifted midpoint    D − C"),
        ("midpoint_near", "Shift at small distance    C − A"),
        ("midpoint_far", "Shift at large distance    D − B"),
        ("interaction", "Interaction    D − B − C + A"),
        ("advantage", "Widen only vs shift only    B − C"),
    ]
    edges = [100 * float(r[z]) for r in rows for z in ("sim_low", "sim_high")]
    low = 5 * math.floor((min(0, min(edges)) - 1) / 5)
    high = 5 * math.ceil((max(0, max(edges)) + 1) / 5)
    ax.set_xlim(low, high)
    ax.set_ylim(-0.5, 5.5)
    ax.set_yticks(range(5, -1, -1), [v for k, v in labels])
    ax.tick_params(axis="y", pad=12, color=INK, labelsize=10.4)
    ax.xaxis.set_major_locator(MultipleLocator(5))
    ax.grid(axis="x", color=GRID, linewidth=0.85)
    ax.axvline(0, color=MUTED, linewidth=1.1)
    for j, (key, _) in enumerate(labels):
        for style, ink, marker, delta in (
            ("short", BLUE, "o", 0.197),
            ("fresh", ORANGE, "D", -0.197),
        ):
            (r,) = [v for v in rows if v["contrast"] == key and v["style"] == style]
            x, left, right = [
                100 * float(r[n]) for n in ("estimate", "sim_low", "sim_high")
            ]
            y = 5 - j + delta
            ax.plot([left, right], [y, y], color=ink, lw=1.7)
            ax.plot(x, y, marker=marker, ms=5.8, markeredgewidth=0, color=ink)
            ax.text(
                1.02,
                y,
                f"{x:+.2f}",
                transform=ax.get_yaxis_transform(),
                ha="left",
                va="center",
                color=ink,
                size=9.6,
            )
    ax.set_xlabel("Difference in binary accuracy (percentage points)", labelpad=8)


def legend(fig, x, y, entries):
    fig.legend(
        handles=[
            Line2D([], [], label=txt, color=ink, marker=mark, lw=1.8, linestyle=style)
            for txt, ink, mark, style in entries
        ],
        ncol=2,
        loc="center left",
        bbox_to_anchor=(x, y),
        borderaxespad=0,
        handlelength=2.6,
        handletextpad=0.7,
        columnspacing=2,
        fontsize=10.4,
    )


def draw(src, out):
    curves = [r for r in read(src, "profiles.csv") if r["scale"] == "read"]
    fx = [r for r in read(src, "effects.csv") if r["scale"] == "read" and r["sim_low"]]
    rates = [100 * float(r["estimate"]) for r in curves]
    bounds = (min(46, min(rates) - 3), max(rates) + 4)
    fig = plt.figure(figsize=(12, 8.35), facecolor="white")
    label(fig, 0.056, 0.955, "LRC-08    /    FIXED DIRECTIONS", 10, TEAL, True)
    label(fig, 0.056, 0.903, "Separating distance from midpoint motion", 20, INK, True)
    label(
        fig,
        0.056,
        0.858,
        "Binary accuracy for 3,072 queries per condition across the same 96 groups, including 19 zero estimates.",
        11,
    )
    legend(
        fig,
        0.052,
        0.808,
        [
            ("Original midpoint", BLUE, "o", "-"),
            ("Midpoint closer to the origin", TEAL, "s", "--"),
        ],
    )
    for j, (style, title) in enumerate(
        (
            ("short", "Original short lists"),
            ("fresh", "New short lists"),
            ("padded", "Padded lists"),
        )
    ):
        ax = fig.add_axes([0.065 + j * 0.319, 0.555, 0.244, 0.195])
        profile(ax, [r for r in curves if r["style"] == style], title, bounds)
    fig.add_artist(Line2D([0.055, 0.946], [0.465, 0.465], color=GRID))
    label(fig, 0.056, 0.422, "Paired effects in the two short formats", 13, INK, True)
    legend(
        fig,
        0.553,
        0.421,
        [("Original lists", BLUE, "o", "-"), ("New lists", ORANGE, "D", "-")],
    )
    forest(fig.add_axes([0.344, 0.116, 0.532, 0.27]), fx)
    label(
        fig,
        0.056,
        0.028,
        "Simultaneous 95% intervals across 24 contrasts, including the 12 rotation-adjusted contrasts reported separately.",
        9.7,
    )
    fig.savefig(out, dpi=180, metadata={"Software": "LRC-08"})
    plt.close(fig)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, default=HERE / "data")
    cli.add_argument("--out", type=Path, default=HERE / "distance.png")
    opt = cli.parse_args()
    draw(opt.data, opt.out)
