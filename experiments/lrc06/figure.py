"""LRC-06 static figures. Rebuild with Matplotlib 3.10.6 from published tables."""

import csv
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
BLUE = "#225683"
TEAL = "#007562"
ORANGE = "#ac4b25"
INK = "#152d40"
MUTED = "#4d6574"
GRID = "#dce6eb"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 14,
        "axes.titlecolor": INK,
    }
)


def load(p):
    with (HERE / p).open() as fp:
        return list(csv.DictReader(fp))


def doc(p):
    return json.loads((HERE / p).read_bytes())


def text(fig, x, y, s, size=10, color=MUTED, bold=False, align="left"):
    fig.text(
        x,
        y,
        s,
        size=size,
        weight="bold" if bold else "regular",
        color=color,
        ha=align,
        va="center",
    )


def title(fig, tag, name, detail):
    text(fig, 0.054, 0.948, tag, 10, TEAL, True)
    text(fig, 0.054, 0.88, name, 21, INK, True)
    text(fig, 0.054, 0.819, detail, 11)
    fig.add_artist(plt.Line2D([0.054, 0.946], [0.783, 0.783], color=GRID, linewidth=1))


def proportion(ax):
    ax.set_ylim(-0.035, 1.05)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.8)


def close():
    pilot = doc("pilot/selection.json")
    main = doc("data/decision.json")
    curve = load("data/resolution.csv")
    trace = doc("data/trace.json")
    fig = plt.figure(figsize=(12.7, 6.45))
    title(
        fig,
        "LRC-06   /   01      DISTANCE AND READOUT",
        "Two close inputs, two sets of demonstrations",
        "Isolated outputs choose the distance. A separate panel tests which assignment distinguishes the endpoints.",
    )
    a = fig.add_axes([0.09, 0.336, 0.338, 0.316])
    b = fig.add_axes([0.563, 0.336, 0.363, 0.316])
    a.set_title("A    Eligible isolated pairs   ·   pilot")
    b.set_title("B    Correct axis and sign in both banks")
    for ax in (a, b):
        proportion(ax)
    z = pilot["counts"]
    xs = [row["k"] for row in z]
    a.axvline(2, color=TEAL, lw=1, ls="--", alpha=0.7)
    a.plot(
        xs,
        [row["same_top"] / 256 for row in z],
        "o-",
        lw=1.6,
        color="#94a7b6",
        label="Same top token",
    )
    a.plot(
        xs,
        [row["eligible"] / 256 for row in z],
        "o-",
        lw=2.2,
        color=TEAL,
        label="All three conditions",
    )
    a.annotate(
        "144 / 256",
        xy=(2, 144 / 256),
        xytext=(2.65, 0.285),
        color=TEAL,
        weight="bold",
        arrowprops=dict(arrowstyle="-", color=TEAL),
        fontsize=10,
    )
    a.set_xticks(xs, ["R", "R/2", "R/4", "R/8", "R/16", "R/32", "R/64"])
    a.set_xlim(-0.15, 6.16)
    a.set_xlabel("Distance between endpoints", labelpad=9)
    a.legend(
        frameon=False, loc="upper left", fontsize=9.35, handlelength=1.6, borderpad=0.15
    )
    levels = ("exact", "0.001", "0.01", "0.1", "binary", "leader")
    for k, color, mark, name in ((2, BLUE, "o", "R/4"), (5, ORANGE, "D", "R/32")):
        values = {
            r["resolution"]: int(r["success_both"]) / int(r["edges"])
            for r in curve
            if r["k"] == str(k)
            and r["subset"] == "common"
            and r["budget"] == "all"
            and int(r["edges"])
        }
        if values:
            b.plot(
                range(6),
                [values[lvl] for lvl in levels],
                marker=mark,
                color=color,
                ms=6,
                lw=2,
                label=name,
            )
    b.set_xticks(range(6), ["Full", ".001", ".01", ".1", "Choice", "Top ID¹"])
    b.set_xlabel("Readout per prompt   ·   rounding step in nats", labelpad=9)
    b.legend(loc="upper right", frameon=False, ncol=2, fontsize=9.35, handlelength=1.6)
    b.set_xlim(-0.2, 5.2)
    text(
        fig,
        0.054,
        0.202,
        "Same leader, both gaps ≥ 0.1, JS ≤ 0.05 nats.",
        10,
        INK,
        True,
    )
    text(fig, 0.054, 0.154, "R/4 was the first distance with at least 128 eligible", 10)
    text(fig, 0.054, 0.116, "edges spread across at least 40 of the 64 groups.", 10)
    text(
        fig,
        0.533,
        0.202,
        f"Same {trace['edges']} eligible edges at both distances.",
        10,
        INK,
        True,
    )
    text(fig, 0.533, 0.154, "64 inputs per edge and bank. One intervening token.", 10)
    text(fig, 0.533, 0.116, "¹ Only whether the top token is X, Y, or neither.", 10)
    text(
        fig,
        0.054,
        0.047,
        f"Main test at R/4   ·   {main['estimates']['success']['count']} / {main['n']} eligible edges, including those ineligible at R/32.",
        9,
        TEAL,
        True,
    )
    fig.savefig(HERE / "distance.png", dpi=165)
    plt.close(fig)


def rotation():
    groups = load("rotation/data/groups.csv")
    estimates = load("rotation/data/estimates.csv")
    truth = {
        (r["plane"], r["j"]): float(r["weight"])
        for r in load("rotation/data/targets.csv")
        if r["axis"] == "d"
    }
    chosen = [
        z
        for z in estimates
        if z["arm"] == "map" and z["eligible"] == "1" and z["bank"] == "A"
    ]
    fig = plt.figure(figsize=(12.7, 6.6))
    title(
        fig,
        "LRC-06   /   02      ROTATED AXES",
        "Estimating an oblique direction from short probes",
        "Each probe spans R/32. The estimator reads candidate log odds and list signs. It never sees the hidden coordinates.",
    )
    a = fig.add_axes([0.11, 0.25, 0.32, 0.412])
    b = fig.add_axes([0.575, 0.25, 0.335, 0.412])
    for ax in (a, b):
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_xticks([-1, -0.5, 0, 0.5, 1])
        ax.set_yticks([-1, -0.5, 0, 0.5, 1])
        ax.grid(color=GRID, lw=0.7)
        ax.set_axisbelow(True)
        ax.axhline(0, color="#9bafb9", lw=0.9)
        ax.axvline(0, color="#9bafb9", lw=0.9)
    a.set_title("A    One dot per eligible coordinate")
    x = [truth[z["plane"], z["j"]] for z in chosen]
    y = [float(z["weight"]) for z in chosen]
    a.scatter(
        x,
        y,
        c=[TEAL if u * v > 0 else ORANGE for u, v in zip(x, y, strict=True)],
        s=15,
        alpha=0.61,
        edgecolors="none",
    )
    a.set_xlabel("True coefficient", labelpad=7)
    a.set_ylabel("Estimated coefficient   ·   bank A", labelpad=6)
    b.set_title("B    One dot per independent group")
    first = [float(z["A_cos"]) for z in groups]
    second = [float(z["B_cos"]) for z in groups]
    b.scatter(
        first, second, c=BLUE, s=24, alpha=0.78, edgecolors="white", linewidth=0.4
    )
    b.set_xlabel("Cosine with hidden axis   ·   A", labelpad=7)
    b.set_ylabel("Cosine with hidden axis   ·   B", labelpad=7)
    decision = doc("rotation/data/decision.json")
    n = decision["eligible"]
    text(
        fig,
        0.054,
        0.104,
        f"Correct sign in A   {decision['extra_counts']['A_hits']} / {n}",
        10,
        TEAL,
        True,
    )
    text(fig, 0.054, 0.058, "Green marks agreement. Orange marks a miss.", 10)
    text(
        fig,
        0.533,
        0.104,
        f"Median cosine   A  {median(first):+.3f}      B  {median(second):+.3f}",
        10,
        BLUE,
        True,
    )
    text(
        fig,
        0.533,
        0.058,
        "All 96 groups, including missing coordinates set to zero.",
        10,
    )
    fig.savefig(HERE / "rotation.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    close()
    rotation()
