"""LRC-04 summary figures. Optional Matplotlib 3.10.6. Source tables are in data/."""

import csv
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
BLUE = "#254e88"
GREEN = "#00675f"
INK = "#142e41"
GRAY = "#506574"
COLORS = {
    "7": ("#d7f0e9", GREEN, "Head 7"),
    "2": ("#ddeafa", BLUE, "Head 2"),
    "withheld": ("#f1f3f5", GRAY, "Unresolved"),
}
FAMILIES = (("byte", "Byte completions"), ("word", "Alphabetic tokens"))
GAPS = (0, 1, 2, 4)
CORNERS = ((1, 1), (1, 4), (4, 1), (4, 4))


def read(path):
    with (path / "grid.csv").open(newline="") as fp:
        rows = {
            (r["family"], *(int(r[k]) for k in ("d", "q", "u", "v"))): r
            for r in csv.DictReader(fp)
        }
    if len(rows) != 56:
        raise ValueError("unexpected grid")
    return rows


def signed(val):
    return f"{float(val):+.4f}".replace("-", "−")


def grid(rows, dest):
    fig = plt.figure(figsize=(12.7, 7.35))
    fig.text(
        0.045,
        0.94,
        "Which head exchange reduced the mapping contrast more?",
        color=INK,
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.045,
        0.889,
        "Block 3   /   22 layouts per cell   /   H = half the difference between the contrasts after swaps 2 and 7",
        color=GRAY,
        fontsize=11.5,
    )
    for index, (kind, title) in enumerate(FAMILIES):
        ax = fig.add_axes([0.09 + index * 0.465, 0.208, 0.405, 0.57])
        ax.set_title(title, fontsize=14, weight="bold", loc="left", pad=16, color=INK)
        ax.set(xlim=(0, 4), ylim=(4, 0))
        ax.set_xticks([0.5 + i for i in range(4)], GAPS)
        ax.set_yticks([0.5 + i for i in range(4)], GAPS)
        ax.tick_params(length=0, labelsize=12, labelcolor=INK, pad=8)
        ax.set_xlabel(
            "Tokens between query key and ending", labelpad=9, fontsize=11, color=GRAY
        )
        if not index:
            ax.set_ylabel(
                "Tokens between example key and ending",
                labelpad=13,
                fontsize=11,
                color=GRAY,
            )
        ax.spines[:].set_visible(False)
        for i, d in enumerate(GAPS):
            for j, q in enumerate(GAPS):
                v = rows[kind, d, q, 4 - d, 4 - q]
                bg, fg, h = COLORS[v["winner"]]
                ax.add_patch(
                    Rectangle(
                        (j + 0.018, i + 0.02),
                        0.964,
                        0.96,
                        facecolor=bg,
                        edgecolor="none",
                    )
                )
                ax.text(
                    j + 0.5,
                    i + 0.25,
                    h,
                    ha="center",
                    va="center",
                    fontsize=10,
                    color=fg,
                    weight="bold",
                )
                ax.text(
                    j + 0.5,
                    i + 0.525,
                    signed(v["estimate"]),
                    ha="center",
                    va="center",
                    fontsize=14,
                    color=INK,
                )
                ax.text(
                    j + 0.5,
                    i + 0.772,
                    f"{float(v['low']):.3f} to {float(v['high']):.3f}".replace(
                        "-", "−"
                    ),
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color=GRAY,
                )
    fig.text(
        0.045,
        0.063,
        "Each cell gives H in nats and its 95% resampling interval. Positive favors 7. A lead also requires a positive baseline and swap effect.",
        fontsize=10.4,
        color=INK,
    )
    fig.text(
        0.045,
        0.026,
        "The decision uses gaps of 1 and 4. Gaps of 0 and 2 are descriptive. All endings stay in place in this grid.",
        fontsize=10.4,
        color=GRAY,
    )
    fig.savefig(dest, dpi=154, facecolor="white", metadata={"Software": "LRC-04"})
    plt.close(fig)


def anchors(rows, dest):
    fig, ax = plt.subplots(2, 4, figsize=(13.25, 7.45), sharex="col", sharey=True)
    fig.subplots_adjust(
        left=0.126, right=0.97, top=0.771, bottom=0.18, wspace=0.265, hspace=0.61
    )
    fig.text(
        0.04,
        0.94,
        "Keeping the gaps while moving the keys",
        fontsize=19,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.04,
        0.888,
        "Rows give the key positions within the example and the query, counted from zero. The diamond is the standard layout.",
        color=GRAY,
        fontsize=11.3,
    )
    for i, (kind, label) in enumerate(FAMILIES):
        fig.text(0.04, 0.804 - i * 0.365, label, weight="bold", fontsize=12, color=INK)
        for j, (d, q) in enumerate(CORNERS):
            panel = ax[i, j]
            panel.axvline(0, color="#738896", lw=1, ls="--", zorder=0)
            for y, (u, v) in enumerate(((0, 0), (0, 3), (3, 0), (3, 3))):
                row = rows[kind, d, q, u, v]
                x, lo, hi = map(float, (row["estimate"], row["low"], row["high"]))
                color = COLORS[row["winner"]][1]
                panel.plot([lo, hi], [y, y], color=color, lw=2.3, zorder=2)
                panel.plot(
                    x,
                    y,
                    marker="D" if row["standard"] == "1" else "o",
                    ms=6.9,
                    color=color,
                    zorder=3,
                )
            panel.set_ylim(3.55, -0.55)
            panel.set_yticks(range(4), ["0, 0", "0, 3", "3, 0", "3, 3"])
            panel.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
            panel.tick_params(length=0, pad=7, colors=GRAY, labelsize=10)
            panel.grid(axis="y", color="#e8eef0", lw=0.8, zorder=-1)
            panel.spines[:].set_visible(False)
            panel.margins(x=0.12)
            if i == 0:
                panel.set_title(f"d = {d}     q = {q}", fontsize=11, color=GRAY, pad=10)
    fig.text(
        0.04,
        0.064,
        "H in nats, 95% intervals over 22 layouts. Horizontal scales vary by column. d is the example gap, q is the query gap.",
        fontsize=10.5,
        color=INK,
    )
    fig.text(
        0.04,
        0.025,
        "Green favors head 7, blue favors head 2, gray is unresolved. Moving the keys also changes filler order or length.",
        fontsize=10.5,
        color=GRAY,
    )
    fig.savefig(dest, dpi=154, facecolor="white", metadata={"Software": "LRC-04"})
    plt.close(fig)


if __name__ == "__main__":
    data = read(HERE / "data")
    grid(data, HERE / "crossover.png")
    anchors(data, HERE / "anchors.png")
