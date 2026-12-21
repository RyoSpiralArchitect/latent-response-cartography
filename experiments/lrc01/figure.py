"""Optional rendering using Matplotlib 3.10.8. Reads saved summaries only."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

root = Path(__file__).resolve().parent
data = root / "data"


def read(p):
    with (data / p).open(newline="") as f:
        return list(csv.DictReader(f))


def groups():
    return [r for r in read("archive/families.csv") if r["scenario"] == "all"]


ink, green, blue, red, light = "#182c40", "#007467", "#4b6082", "#b74819", "#e6ebef"
plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": ink,
        "ytick.color": ink,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)
fig, axs = plt.subplots(
    1, 3, figsize=(14.8, 5.5), gridspec_kw={"width_ratios": [1.12, 1.05, 1.05]}
)
fig.subplots_adjust(left=0.05, bottom=0.245, right=0.98, top=0.69, wspace=0.54)
fig.text(
    0.026,
    0.932,
    "LRC–01    /    PYTHIA–70M    ·    STEP 143000",
    color=green,
    weight="bold",
    size=10,
)
fig.text(
    0.026,
    0.83,
    "A change in log odds can leave the preferred answer unchanged",
    size=20,
    weight="bold",
)
for ax, name in zip(
    axs, ["A   Saved frames", "B   New binding panel", "C   Token transfer probes"]
):
    ax.set_title(name, weight="bold", loc="left", fontsize=13, pad=16)
    ax.tick_params(length=0, pad=5)
    ax.grid(axis="x", color=light)
    ax.set_axisbelow(True)
ax = axs[0]
g = groups()
for i, r in enumerate(g):
    x, y = r["raw"], r["relative"]
    ax.plot([int(x) / 4096, int(y) / 4096], [i, i], color="#b5c2ce", lw=3)
for k, c, label in [("raw", green, "Raw"), ("relative", red, "D-relative")]:
    ax.scatter(
        [int(r[k]) / 4096 for r in g],
        range(6),
        s=48,
        color=c,
        label=label,
        zorder=3,
        edgecolors="white",
        linewidth=0.5,
    )
ax.set_yticks(range(6), [r["family"] for r in g])
ax.set_ylim(5.6, -0.65)
ax.set_xticks([0, 0.25, 0.5, 0.75])
ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
ax.legend(frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.47, -0.39))
ax.set_xlabel("Pass both margins and S ≥ 1 nat", labelpad=10)

ax = axs[1]
s = json.loads((data / "panel/summary.json").read_text())["primary"]
labels = ["D-relative", "Raw", "Whole vocab."]
for i, (k, c) in enumerate([("relative", red), ("raw", green), ("top_both", blue)]):
    ax.barh(i, s[k], height=0.48, color=c)
    ax.text(s[k] + 8, i, str(s[k]), va="center", weight="bold", color=c)
ax.set_yticks(range(3), labels)
ax.invert_yaxis()
ax.set_xlim(0, 512)
ax.set_xticks([0, 128, 256, 384, 512])
ax.set_xlabel("Both endpoints pass / 512 cells", labelpad=10)

ax = axs[2]
rows = read("panel/blocks.csv")
for i, (name, label) in enumerate(
    [
        ("reference", "Fresh"),
        ("x_only", "X only"),
        ("y_only", "Y only"),
        ("xy_only", "X + Y"),
        ("f_only", "Fillers"),
    ]
):
    xs = [float(r["c"]) for r in rows if r["panel"] == name]
    ax.scatter(
        xs,
        [i + (j - 7.5) * 0.027 for j in range(len(xs))],
        color=red if "x" in name else blue,
        s=17,
        alpha=0.75,
    )
ax.set_yticks(range(5), ["Fresh", "X only", "Y only", "X + Y", "Fillers"])
ax.set_ylim(4.5, -0.5)
ax.set_xlim(-755, 55)
ax.set_xticks([-700, -500, -300, -100, 0])
ax.set_xlabel("Mean D baseline across 4 cells (nats)", labelpad=10)
fig.text(
    0.365,
    0.093,
    "B    Raw and D-relative use strict signs. Whole vocabulary requires two unique top-1 hits.",
    fontsize=9,
)
fig.text(
    0.365,
    0.049,
    "C    Each row shows 16 matched blocks. X is ID 212. These probes are exploratory.",
    fontsize=9,
)
fig.savefig(root / "contrasts.png", dpi=155)
