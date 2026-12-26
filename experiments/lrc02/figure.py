"""Optional figure from the saved summaries. Matplotlib 3.10.6 and DejaVu Sans."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, PercentFormatter

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
INK, SUB, FAINT = "#193046", "#4a6070", "#e1e8ec"
GREEN, ORANGE, BLUE, GREY = "#007461", "#bb511f", "#658bad", "#d2dce5"
OUTCOMES = [
    ("raw", "Both correct", GREEN),
    ("reverse", "Both reversed", ORANGE),
    ("both_x", "X twice", BLUE),
    ("both_y", "Y twice", GREY),
]


def table(name):
    with (DATA / name).open(newline="") as fp:
        return list(csv.DictReader(fp))


def outcomes(ax):
    data = {(r["panel"], r["arm"]): r for r in table("arms.csv")}
    groups = [
        (
            "New byte pairs",
            [
                ("bytes", "merge", "One merged"),
                ("bytes", "both", "Both separate"),
                ("bytes", "same", "Demo prefix"),
                ("bytes", "direct", "Direct K3"),
            ],
        ),
        (
            "ID 212 vs. abin",
            [
                ("mixed", "ua", "ASCII"),
                ("mixed", "uv", "New fragment"),
                ("mixed", "uu", "Demo prefix"),
            ],
        ),
        (
            "ID 212 vs. another byte",
            [
                ("tail", "ua", "ASCII"),
                ("tail", "uv", "New fragment"),
                ("tail", "uu", "Demo prefix"),
            ],
        ),
    ]
    n = 0
    ticks = []
    labels = []
    for group, arms in groups:
        ax.text(-0.43, n, group, fontsize=11.2, fontweight="bold", va="center")
        ax.text(1.04, n, "Correct / cells", fontsize=9, color=SUB, va="center")
        for family, tag, label in arms:
            n += 1
            r = data[family, tag]
            count = int(r["cells"])
            start = 0
            for key, _, color in OUTCOMES:
                width = int(r[key]) / count
                ax.barh(n, width, left=start, color=color, height=0.64, lw=0)
                start += width
            if int(r["tie"]) or abs(start - 1) > 1e-10:
                raise ValueError("outcome partition needs a tie category")
            ticks.append(n)
            labels.append(label)
            ax.text(
                1.04,
                n,
                f"{int(r['raw']):,} / {count:,}",
                va="center",
                fontsize=10,
                color=INK,
            )
        n += 1.55
    ax.set_yticks(ticks, labels)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlim(0, 1)
    ax.set_ylim(n - 0.7, -0.6)
    ax.set_title("A    Choices for the two queries", loc="left", x=-0.43, pad=21)
    ax.legend(
        handles=[Patch(color=c, label=t, lw=0) for _, t, c in OUTCOMES],
        loc="upper left",
        bbox_to_anchor=(-0.465, -0.10),
        ncol=2,
        columnspacing=1.6,
        handlelength=1,
        fontsize=10,
    )


def effects(ax):
    q = table("quartets.csv")
    final = json.loads((DATA / "decision.json").read_text())["metrics"]
    ax.set_title("B    Paired change in success rate", loc="left", x=-0.16, pad=21)
    ax.axvline(0, color=SUB, lw=1, alpha=0.7)
    ax.axhline(10.85, color=FAINT, lw=1)
    series = [
        ("delta_raw", GREEN, "o", "Observed"),
        ("delta_controlled", ORANGE, "D", "Minus unrelated-query change"),
    ]
    for i, r in enumerate(q):
        vals = [100 * float(r[key]) for key, *_ in series]
        ax.plot(vals, [i, i], color="#93a5b1", lw=1.7)
        for v, (_, color, marker, _) in zip(vals, series, strict=True):
            ax.scatter(
                v,
                i,
                color=color,
                s=42 if marker == "o" else 23,
                marker=marker,
                zorder=3,
                edgecolor="white",
                linewidth=0.45,
            )
    for i, (key, color, marker, _) in enumerate(series):
        metric = final[key]
        mid = 100 * metric["mean"]
        low, high = [100 * n for n in metric["ci95"]]
        ax.errorbar(
            mid,
            11.65 + i,
            xerr=[[mid - low], [high - mid]],
            fmt=marker,
            color=color,
            ms=7,
            capsize=3.5,
            lw=2,
        )
    ax.set_yticks(
        [*range(11), 11.65, 12.65],
        [f"Q{i:02}" for i in range(11)] + ["All", "Adjusted"],
    )
    ax.set_ylim(13.45, -1.1)
    ax.margins(x=0.12)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.set_xlabel(
        "Both separate minus one merged  (percentage points)", fontsize=10, labelpad=9
    )
    ax.legend(
        handles=[
            Line2D([], [], marker=m, ls="", color=c, label=label, markersize=7)
            for _, c, m, label in series
        ],
        loc="upper left",
        bbox_to_anchor=(-0.19, -0.13),
        ncol=2,
        handlelength=1,
        fontsize=10,
        columnspacing=1,
    )


def draw():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.2,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "text.color": INK,
            "axes.labelcolor": SUB,
            "xtick.color": SUB,
            "ytick.color": INK,
            "legend.frameon": False,
            **{"axes.spines." + k: False for k in ("top", "bottom", "left", "right")},
        }
    )
    fig = plt.figure(figsize=(14, 7.8))
    fig.text(
        0.037,
        0.941,
        "LRC–02    /    PYTHIA–70M    ·    STEP 143000",
        color=GREEN,
        weight="bold",
        size=10,
    )
    fig.text(
        0.037,
        0.871,
        "When does changing the last token recover both answers?",
        size=20,
        weight="bold",
    )
    a = fig.add_axes([0.16, 0.22, 0.286, 0.53])
    b = fig.add_axes([0.633, 0.22, 0.327, 0.53])
    for ax in (a, b):
        ax.tick_params(length=0, pad=7)
        ax.grid(axis="x", color=FAINT, linewidth=0.7)
        ax.set_axisbelow(True)
    outcomes(a)
    effects(b)
    fig.text(
        0.037,
        0.042,
        "A   Demo prefix repeats the same fragment as in the examples. Direct K3 omits it.",
        size=9.35,
        color=SUB,
    )
    fig.text(
        0.55,
        0.042,
        "B   192 comparisons per quartet. Whiskers resample 11 quartets (95%).",
        size=9.35,
        color=SUB,
    )
    fig.savefig(
        ROOT / "choices.png",
        dpi=160,
        facecolor="white",
        metadata={"Software": "LRC-02"},
    )
    plt.close(fig)


if __name__ == "__main__":
    draw()
