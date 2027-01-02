"""Plot archived LRC-09 bins and the two sets of pairs fixed in FIND. Matplotlib 3.10.6."""

import csv
import json
import math
from pathlib import Path
import sys
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MultipleLocator

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "confirm"
INK = "#123247"
MUTED = "#4c6676"
BORDER = "#dbe5e8"
TEAL = "#00766c"
OCHRE = "#a84919"
BLUE = "#315691"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "text.color": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.labelcolor": MUTED,
        "axes.axisbelow": True,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        **{"axes.spines." + k: False for k in ("top", "right", "left", "bottom")},
        "legend.frameon": False,
        "savefig.dpi": 165,
    }
)


def table(name):
    with (DATA / (name + ".csv")).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def note(fig, x, y, s, size=10, color=MUTED, bold=False, ha="left"):
    fig.text(
        x,
        y,
        s,
        color=color,
        size=size,
        weight="bold" if bold else "regular",
        ha=ha,
        va="center",
    )


def save(fig, out, name):
    with (out / (name + ".png")).open("xb") as f:
        fig.savefig(
            f,
            format="png",
            metadata={"Software": "Matplotlib " + matplotlib.__version__},
        )
    plt.close(fig)


def curve(out):
    rows = table("bins")
    fig = plt.figure(figsize=(11.5, 6.35))
    note(
        fig,
        0.043,
        0.93,
        "Do nearby words take the same side with new keys?",
        18,
        INK,
        True,
    )
    note(
        fig,
        0.043,
        0.862,
        "Cross-context agreement in CONFIRM  ·  192 new key pairs  ·  3,376 or 3,377 pairs per bin, ranked by voting weight",
        10.5,
    )
    ax = fig.add_axes([0.09, 0.352, 0.86, 0.393])
    xx = [int(r["bin"]) for r in rows]
    ax.grid(axis="y", color=BORDER, lw=0.8)
    ax.axhline(50, color=INK, lw=1, ls=(0, (4, 4)))
    for kind, color, m, label in (
        ("other", TEAL, "o", "Different solo leaders"),
        ("same", OCHRE, "D", "Same solo leader"),
    ):
        values = [float(row[kind + "_agree"] or "nan") for row in rows]
        count = sum(int(r[kind + "_n"]) for r in rows)
        ax.plot(
            xx,
            values,
            marker=m,
            ms=5.8,
            lw=2,
            color=color,
            mec="white",
            mew=0.7,
            label=f"{label}   ({count:,} pairs)",
        )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.01, 1.015),
        ncol=2,
        borderaxespad=0,
        handlelength=2.2,
    )
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.yaxis.set_major_locator(MultipleLocator(2))
    ax.set_xticks([])
    ax.set_xlim(0.4, 20.6)
    ax.margins(y=0.16)
    note(fig, 0.09, 0.296, "Number of pairs with the same solo leader", 10, INK, True)
    ax = fig.add_axes([0.09, 0.139, 0.86, 0.113])
    ns = [int(r["same_n"]) for r in rows]
    ax.bar(xx, ns, color="#d78a56", width=0.69)
    for x, n in zip(xx, ns):
        ax.text(
            x,
            n + max(ns) * 0.045,
            str(n),
            color=OCHRE,
            ha="center",
            size=8,
            va="bottom",
        )
    ax.set_ylim(0, 1.32 * max(ns))
    ax.set_yticks([])
    ax.set_xticks(xx)
    ax.tick_params(pad=6)
    ax.set_xlim(0.4, 20.6)
    note(fig, 0.09, 0.05, "1   Closest", 10, INK, True)
    note(fig, 0.52, 0.05, "Rank on the map selected in FIND", 10, MUTED, ha="center")
    note(fig, 0.95, 0.05, "20   Farthest", 10, INK, True, "right")
    save(fig, out, "agreement")


def comparison(out):
    rows = table("ends")
    result = json.loads((DATA / "decision.json").read_text())
    fig = plt.figure(figsize=(11.5, 6.05))
    note(
        fig,
        0.043,
        0.923,
        "Do the two groups still diverge with new keys?",
        18,
        INK,
        True,
    )
    note(
        fig,
        0.043,
        0.852,
        "Each dot is one word pair. Selection used FIND only. The 99% intervals apply to group means in CONFIRM.",
        10.5,
    )
    low = (
        math.floor(
            min(50.0, *(float(row[k]) for row in rows for k in ("find", "confirm"))) / 5
        )
        * 5
        - 1
    )
    high = (
        math.ceil(
            max(50.0, *(float(row[k]) for row in rows for k in ("find", "confirm"))) / 5
        )
        * 5
        + 1
    )
    for pos, (kind, title, color) in enumerate(
        [
            ("near", "Near on the map, different solo leaders", TEAL),
            ("far", "Far on the map, same solo leader", OCHRE),
        ]
    ):
        x = 0.087 + pos * 0.475
        note(fig, x, 0.756, title, 11, INK, True)
        ax = fig.add_axes([x, 0.189, 0.37, 0.505])
        ax.plot([low, high], [low, high], color=BORDER, lw=1.5)
        ax.axhline(50, color=MUTED, lw=1, ls="--")
        ax.axvline(50, color=MUTED, lw=1, ls="--")
        ax.grid(color=BORDER, lw=0.5)
        group = [r for r in rows if r["kind"] == kind]
        ax.scatter(
            [float(r["find"]) for r in group],
            [float(r["confirm"]) for r in group],
            s=39,
            color=color,
            alpha=0.78,
            edgecolors="white",
            linewidth=0.6,
            zorder=3,
        )
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(MultipleLocator(5))
            axis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_xlabel("Agreement in FIND")
        if not pos:
            ax.set_ylabel("Agreement in CONFIRM")
        y, lo, h = result["found"][kind]
        note(
            fig,
            x,
            0.047,
            f"{len(group)} pairs    {y:.2f}%   [ {lo:.2f},  {h:.2f} ]",
            11,
            color,
            True,
        )
    save(fig, out, "pairs")


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir()
    curve(folder)
    comparison(folder)
