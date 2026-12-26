"""Block-3 swaps on the four-key panel. Optional Matplotlib 3.10.6."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
INK = "#132e45"
DIM = "#4f6472"
LIGHT = "#e3ebee"
TEAL = "#00776f"
BLUE = "#235b9b"
RUST = "#aa512b"


def panel(data, file, key):
    with (data / file).open(newline="") as fp:
        return {r[key]: r for r in csv.DictReader(fp) if r["panel"] == "four_keys"}


def draw(data, out):
    effects = panel(data, "effects.csv", "metric")
    behavior = panel(data, "behavior.csv", "mode")
    h = json.loads((data / "decision.json").read_bytes())["selected"]
    hname = f"h{h}"
    j0 = float(effects["J_clean"]["estimate"])
    rows = [
        *(
            (f"h{i}", f"Head {i}" + ("   ·   selected" if i == h else ""), i)
            for i in range(8)
        ),
        ("rest", "Other seven together", 8.6),
        ("all", "All eight together", 9.6),
        ("terminal", "Whole final state", 10.6),
        ("key_k", "K at query key", 12.6),
        ("key_v", "V at query key", 13.6),
        ("key_kv", "K + V at query key", 14.6),
        ("spacers", "K + V at four spacers", 15.6),
        ("last_qkv", "Q + K + V at ending", 16.6),
    ]
    n = int(behavior["clean"]["n"])

    def point(name, field):
        return float(effects["E_" + name][field])

    mn = min(0, j0, min(point(m, "low") for m, _, _ in rows))
    mx = max(0, j0, max(point(m, "high") for m, _, _ in rows))
    span = mx - mn or 1
    fig = plt.figure(figsize=(11.6, 8.35), facecolor="white")
    ax = fig.add_axes((0.24, 0.146, 0.414, 0.68))
    fig.text(
        0.028,
        0.933,
        "How much does each swap change the mapping contrast?",
        fontsize=18.4,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.028,
        0.89,
        f"LRC-03H    /    Block 3    /    Four keys, four intervening tokens    /    Head {h} selected on the one-token panel",
        fontsize=11,
        color=DIM,
    )
    labels = [
        (0.028, "Swapped at the ending", "left"),
        (0.24, "Half-drop in signed contrast (nats)", "left"),
        (0.747, "Estimate", "right"),
        (0.866, "Choice flips", "right"),
        (0.977, "Top changes", "right"),
    ]
    for x, label, align in labels:
        fig.text(x, 0.85, label, fontsize=10, color=INK, ha=align, weight="bold")
    ax.set_xlim(mn - 0.08 * span, mx + 0.08 * span)
    ax.set_ylim(17.23, -0.55)
    ax.set_yticks([])
    ax.tick_params(axis="x", colors=DIM, labelsize=9.7, length=0, pad=6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=LIGHT, linewidth=0.7, alpha=0.72)
    ax.axvline(0, color=DIM, lw=1.2)
    ax.axvline(j0, color=TEAL, lw=1.25, ls=(0, (4, 3)))
    ax.axvline(j0 / 2, color=RUST, lw=1.25, ls=(0, (2, 3)))

    def to_fig(y):
        return fig.transFigure.inverted().transform(ax.transData.transform((0, y)))[1]

    fig.text(
        0.028,
        to_fig(11.62),
        f"Inputs to head {h} only",
        weight="bold",
        fontsize=10.4,
        color=INK,
        va="center",
    )
    for mode, label, y in rows:
        center, lo, hi = [point(mode, k) for k in ("estimate", "low", "high")]
        b = behavior[mode]
        assert int(b["n"]) == n
        important = mode == hname
        color = TEAL if important else BLUE if y > 11 else INK
        marker = "D" if important else ("s" if y > 11 else "o")
        if important:
            ax.axhspan(y - 0.41, y + 0.41, color="#e9f5f2", zorder=-1)
        ax.plot([lo, hi], [y, y], color=color, lw=1.9, solid_capstyle="round")
        ax.scatter(
            center, y, color=color, s=46 if important else 32, marker=marker, zorder=3
        )
        f = to_fig(y)
        fig.text(
            0.028,
            f,
            label,
            ha="left",
            va="center",
            fontsize=10.6,
            color=color,
            weight="bold" if important else "normal",
        )
        for x, t in (
            (0.747, f"{center:+.6f}"),
            (0.866, f"{int(b['flipped']):,}"),
            (0.977, f"{int(b['changed']):,}"),
        ):
            fig.text(
                x,
                f,
                t.replace("-", "−"),
                ha="right",
                va="center",
                color=color,
                weight="bold" if important else "normal",
                fontsize=10.25,
            )
    fig.text(
        0.028,
        0.071,
        f"Intervals resample 22 frame pairs.   Counts compare with the original {n:,} task queries.",
        fontsize=10.3,
        color=DIM,
    )
    fig.text(0.028, 0.031, "0 = no change", color=DIM, fontsize=10.2)
    fig.text(
        0.216,
        0.031,
        f"Dotted line    zero remaining contrast ({j0 / 2:.5f})",
        color=RUST,
        fontsize=10.2,
    )
    fig.text(
        0.599,
        0.031,
        f"Dashed line    full sign reversal ({j0:.5f})",
        color=TEAL,
        fontsize=10.2,
    )
    fig.savefig(out, dpi=165, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def stable(data, out):
    with (data / "stable.csv").open(newline="") as fp:
        rows = list(csv.DictReader(fp))
    fig, axes = plt.subplots(
        1, 3, figsize=(11.6, 5.8), sharex=True, sharey=True, facecolor="white"
    )
    fig.subplots_adjust(left=0.087, right=0.976, bottom=0.228, top=0.681, wspace=0.115)
    fig.text(
        0.028,
        0.905,
        "When every choice and vocabulary leader stays fixed",
        fontsize=18.2,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.028,
        0.84,
        f"Post hoc    /    The same {len(rows)} four-list groups under six conditions    /    Four keys, four intervening tokens",
        fontsize=10.6,
        color=DIM,
    )
    for ax, mode, label, color in zip(
        axes,
        ("h7", "h2", "terminal"),
        ("Head 7", "Head 2", "Whole final state"),
        (TEAL, BLUE, RUST),
        strict=True,
    ):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5, labelsize=9.4, colors=DIM)
        ax.set_xlim(-0.004, 0.083)
        ax.set_ylim(-0.085, 0.085)
        ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08])
        ax.set_yticks([-0.08, -0.04, 0, 0.04, 0.08])
        ax.grid(axis="y", color=LIGHT, linewidth=0.7)
        ax.axhline(0, color=DIM, lw=1)
        ax.axvline(0, color=DIM, lw=1)
        for t in (1, -1):
            ax.plot(
                [0, 0.08],
                [0, t * 0.08],
                color=DIM,
                linestyle=(0, (3, 3)),
                lw=1,
                alpha=0.7,
            )
        for fixed in ("0", "1"):
            pairs = [
                (float(r["clean"]), float(r[mode]))
                for r in rows
                if r["constant"] == fixed
            ]
            x, y = zip(*pairs, strict=True)
            ax.scatter(
                x,
                y,
                s=24 if fixed == "0" else 34,
                marker="o" if fixed == "0" else "D",
                color=color,
                alpha=0.59 if fixed == "0" else 0.95,
                edgecolor="none",
                zorder=3,
            )
        n = sum(float(r["clean"]) > 0 > float(r[mode]) for r in rows)
        ax.text(
            0,
            1.115,
            label,
            fontsize=12,
            weight="bold",
            color=color,
            transform=ax.transAxes,
        )
        ax.text(
            0,
            1.035,
            f"{n}/{len(rows)} positive to negative",
            fontsize=10,
            color=INK,
            transform=ax.transAxes,
        )
    axes[0].set_ylabel("Interaction after exchange (nats)", fontsize=10.5, color=INK)
    fig.text(
        0.53,
        0.129,
        "Interaction before exchange (nats)",
        ha="center",
        fontsize=10.5,
        color=INK,
    )
    fig.text(
        0.028,
        0.045,
        "Dashed lines show no change and exact reversal. Diamonds mark the 19 groups with identical choices and leaders even across queries.",
        fontsize=9.4,
        color=DIM,
    )
    fig.savefig(out, dpi=165, metadata={"Software": "Matplotlib"})
    plt.close(fig)


if __name__ == "__main__":
    draw(HERE / "data", HERE / "head-swaps.png")
    stable(HERE / "data", HERE / "stable.png")
