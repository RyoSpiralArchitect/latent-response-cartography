"""All 96 values of the joint direction count. Optional Matplotlib 3.10.6."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parent
INK = "#132e45"
DIM = "#4f6472"
RAMP = LinearSegmentedColormap.from_list("amount", ["#f0f7f7", "#8bcfc5", "#005b55"])
FAMILIES = (
    ("tail_fragment", "ID 212 · fragment"),
    ("tail_ascii", "ID 212 · ASCII"),
    ("pair_fragment", "Other bytes · fragment"),
)
GAPS = (0, 1, 2, 4)


def main():
    with (ROOT / "data/arms.csv").open(newline="") as fp:
        vals = {
            (r["family"], r["order"], int(r["d"]), int(r["q"])): int(r["joint"])
            for r in csv.DictReader(fp)
        }
    if len(vals) != 96 or min(vals.values()) < 0 or max(vals.values()) > 176:
        raise ValueError("coverage")
    fig = plt.figure(figsize=(11.2, 7.15), facecolor="white")
    fig.text(
        0.028,
        0.933,
        "Direction follows both assignments",
        fontsize=19,
        color=INK,
        weight="bold",
    )
    fig.text(
        0.028,
        0.884,
        "LRC-03B   /   Counts out of 176 assignment pairs   /   Rows give the example gap, columns the query gap",
        fontsize=10.6,
        color=DIM,
    )
    for i, order in enumerate(("regular", "mixed")):
        y = (0.492, 0.135)[i]
        fig.text(
            0.03,
            y + 0.148,
            order.capitalize(),
            fontsize=12,
            weight="bold",
            color=INK,
            va="center",
        )
        fig.text(0.03, y + 0.106, "order", fontsize=11, color=DIM, va="center")
        for j, (family, name) in enumerate(FAMILIES):
            left = 0.157 + 0.281 * j
            if i == 0:
                fig.text(
                    left + 0.117,
                    0.812,
                    name,
                    ha="center",
                    fontsize=12,
                    weight="bold",
                    color=INK,
                )
            ax = fig.add_axes([left, y, 0.234, 0.29])
            arr = [[vals[family, order, d, q] for q in GAPS] for d in GAPS]
            ax.imshow(
                arr, cmap=RAMP, aspect="auto", vmin=0, vmax=176, interpolation="nearest"
            )
            for row, values in enumerate(arr):
                for col, v in enumerate(values):
                    r, g, b, _ = RAMP(v / 176)
                    ink = (
                        "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.52 else INK
                    )
                    ax.text(
                        col,
                        row,
                        str(v),
                        ha="center",
                        va="center",
                        color=ink,
                        weight="bold",
                        fontsize=12,
                    )
            for s in ax.spines.values():
                s.set_visible(False)
            for cut in (0.5, 1.5, 2.5):
                ax.axhline(cut, color="white", lw=1.6)
                ax.axvline(cut, color="white", lw=1.6)
            ax.set_xticks(range(4), GAPS)
            ax.set_yticks(range(4), GAPS)
            ax.tick_params(length=0, colors=DIM, labelsize=10.5, pad=5)
    fig.text(
        0.028,
        0.037,
        "Gap in tokens. Each pair must follow opposite directions at both endings, before and after the assignment swap.",
        fontsize=10,
        color=DIM,
    )
    fig.savefig(ROOT / "distances.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
