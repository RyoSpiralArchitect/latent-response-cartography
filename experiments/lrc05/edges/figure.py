"""Plot the signed within-edge mapping contrasts. Matplotlib 3.10.6."""

from pathlib import Path
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
BLUE = "#214f83"
GREEN = "#006757"
RUST = "#9c4827"
INK = "#162f42"
GRAY = "#4d6674"
PALE = "#e0e8ed"


def view():
    with (HERE / "data/contrasts.csv").open(newline="") as src:
        items = {
            (r["q"], r["mode"], r["plane"], r["bank"], r["edge"], r["positive"]): float(
                r["G1"]
            )
            for r in csv.DictReader(src)
            if r["arm"] == "map"
        }
    fig = plt.figure(figsize=(12.4, 8.35))
    fig.text(
        0.045,
        0.941,
        "The same edge before and after a terminal exchange",
        fontsize=18.6,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.045,
        0.887,
        "Mapping contrast G   /   384 edges × 2 context banks per panel",
        fontsize=11.2,
        color=GRAY,
    )
    for x, color, ls, cap in [
        (0.596, GREEN, "--", "Unchanged"),
        (0.769, RUST, "-", "Exact reversal"),
    ]:
        fig.add_artist(
            Line2D(
                [x, x + 0.035],
                [0.895, 0.895],
                lw=1.6,
                color=color,
                ls=ls,
                transform=fig.transFigure,
            )
        )
        fig.text(x + 0.047, 0.887, cap, color=color, fontsize=11.4)
    for i, (q, lower, upper) in enumerate((("1", -0.035, 0.5), ("4", -0.035, 0.205))):
        keys = [key[2:] for key in items if key[:2] == (q, "clean")]
        before = [items[q, "clean", *k] for k in keys]
        if len(keys) != 768:
            raise ValueError("coverage")
        for j, (mode, title) in enumerate(
            (("h7", "Head 7"), ("h2", "Head 2"), ("full", "Full state at block 3"))
        ):
            after = [items[q, mode, *k] for k in keys]
            if not (
                lower < min(before)
                and max(before) < upper
                and max(map(abs, after)) < upper
            ):
                raise ValueError("clipped point")
            changes = sum(x * y < 0 for x, y in zip(before, after, strict=True))
            ax = fig.add_axes((0.093 + 0.306 * j, 0.545 - 0.389 * i, 0.248, 0.278))
            if i == 0:
                ax.set_title(
                    title, loc="left", fontsize=13.7, color=INK, pad=14, weight="bold"
                )
            ax.set(xlim=(lower, upper), ylim=(-upper, upper))
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, labelsize=9.6, labelcolor=INK, pad=5)
            ax.grid(color=PALE, lw=0.7)
            ax.set_axisbelow(True)
            ax.axhline(0, color=GRAY, lw=0.8)
            ax.axvline(0, color=GRAY, lw=0.8)
            ax.plot(
                [lower, upper], [lower, upper], ls="--", color=GREEN, lw=1.25, zorder=2
            )
            ax.plot([lower, upper], [-lower, -upper], color=RUST, lw=1.25, zorder=2)
            ax.scatter(before, after, c=BLUE, s=8, alpha=0.38, lw=0, zorder=3)
            if j == 0:
                ax.set_ylabel(
                    ("1 token" if i == 0 else "4 tokens") + "   /   G after",
                    fontsize=11,
                    color=GRAY,
                    labelpad=8,
                )
            ax.text(
                0.53,
                -0.213,
                f"Sign reversed on {changes} / 768",
                ha="center",
                va="center",
                color=INK,
                fontsize=10.4,
                transform=ax.transAxes,
            )
    fig.text(
        0.522,
        0.047,
        "G before exchange in nats   ·   Each row shares a scale across its three panels.",
        ha="center",
        fontsize=11.3,
        color=GRAY,
    )
    fig.savefig(
        HERE / "exchange.png",
        dpi=176,
        facecolor="white",
        metadata={"Software": "Matplotlib"},
    )
    plt.close(fig)


if __name__ == "__main__":
    view()
