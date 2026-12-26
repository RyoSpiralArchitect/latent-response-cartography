"""Static overview of the opposed task. Optional Matplotlib 3.10.6."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = Path(__file__).resolve().parent
INK = "#132e45"
DIM = "#4f6472"
LIGHT = "#e5edf1"
GREEN = "#00776f"
BLUE = "#235b9b"
AMBER = "#ad532a"
FAMILIES = (
    ("tail_fragment", "Bytes after a fragment"),
    ("tail_ascii", "Bytes after ASCII"),
    ("word_ascii", "Words after ASCII"),
)
MODES = ("adjacent", "same", "switch", "fresh")
LABELS = ("Adjacent", "Same spacer", "New at test", "All different")


def main():
    with (ROOT / "data/arms.csv").open(newline="") as fp:
        r = {
            (v["family"], v["mode"]): v
            for v in csv.DictReader(fp)
            if v["task"] == "opposed"
        }
    fig = plt.figure(figsize=(11.2, 6.7), facecolor="white")
    ax = fig.add_axes((0.035, 0.035, 0.94, 0.935))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    def put(x, y, label, size=10, color=INK, bold=False, align="left"):
        ax.text(
            x,
            y,
            label,
            va="center",
            ha=align,
            fontsize=size,
            color=color,
            fontweight="bold" if bold else "normal",
        )

    put(0, 96.8, "How much survives a one-token gap?", 19, bold=True)
    put(
        0,
        91.6,
        "LRC-03   /   Opposite mappings for the same two keys   /   Pythia-70M   /   44 frames",
        10,
        DIM,
    )
    heads = (
        (29, "Both assignments", "joint", 352, GREEN),
        (53.6, "Four two-choice hits", "four", 704, BLUE),
        (78.2, "Four top-1 hits", "top", 704, AMBER),
    )
    put(0, 84, "Example and query", 11, bold=True)
    put(0, 80.3, "59 tokens at every setting", 9, DIM)
    for start, label, _, den, color in heads:
        put(start, 84, label, 10.8, color, True)
        put(
            start,
            80.3,
            ("Ordering in 352 pairs" if den == 352 else "Correct in 704 lists"),
            9,
            DIM,
        )
    for i, (family, title) in enumerate(FAMILIES):
        y = 75.1 - 23 * i
        ax.plot([0, 99.5], [y + 1.6, y + 1.6], lw=0.8, color="#b7c8d0")
        put(0, y - 0.8, title, 10.5, INK, True)
        for j, mode in enumerate(MODES):
            row = y - 5.0 - 4.25 * j
            if j == 3:
                ax.add_patch(
                    Rectangle((0, row - 1.97), 99.5, 3.98, color="#f1f6f7", zorder=-1)
                )
            put(1.7, row, LABELS[j], 9.8, INK if j == 3 else DIM, j == 3)
            for x, _, key, den, color in heads:
                n = int(r[family, mode][key])
                ax.add_patch(Rectangle((x, row - 0.8), 15.8, 1.6, fc=LIGHT))
                ax.add_patch(Rectangle((x, row - 0.8), 15.8 * n / den, 1.6, fc=color))
                put(x + 20.1, row, str(n), 10, INK, j == 3, "right")
    put(
        0,
        5.3,
        "Ordering compares the two keys within each fragment. A correct ordering can leave both keys choosing the same candidate.",
        9.1,
        DIM,
    )
    put(
        0,
        1.8,
        "All different uses eight distinct spacers in the examples and an unseen ninth spacer at test. Bars span 0 to 100% of each column.",
        9.1,
        DIM,
    )
    fig.savefig(ROOT / "gap.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    main()
