"""LRC-05. Explanatory diagram and figures drawn from the archived CSVs. Matplotlib 3.10.6."""

import csv
from pathlib import Path
from math import sqrt

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle
from matplotlib.ticker import MaxNLocator

HERE = Path(__file__).resolve().parent
BLUE = "#23517e"
GREEN = "#006858"
RUST = "#9c4827"
INK = "#162f42"
GRAY = "#4d6674"
PALE = "#e0e8ed"
GAPS = [("1", BLUE, "o"), ("4", RUST, "D")]
CORNERS = ((1, 1), (-1, 1), (-1, -1), (1, -1))
ANCHORS = ((1, 0), (0, 1), (-1, 0), (0, -1))


def read(folder, stem):
    with (folder / (stem + ".csv")).open(newline="") as fp:
        return list(csv.DictReader(fp))


def label(fig, x, y, text, size, color=INK, bold=False, align="left"):
    fig.text(
        x,
        y,
        text,
        color=color,
        fontsize=size,
        weight="bold" if bold else "normal",
        ha=align,
        va="center",
    )


def save(fig, destination):
    fig.savefig(
        destination, dpi=174, facecolor="white", metadata={"Software": "Matplotlib"}
    )
    plt.close(fig)


def arrangement(dest):
    fig = plt.figure(figsize=(12.2, 6.65))
    label(
        fig,
        0.045,
        0.930,
        "One pair of inputs, two ways to label the examples",
        19,
        bold=True,
    )
    label(
        fig,
        0.045,
        0.875,
        "The numbered inputs stay fixed. Only the answers attached to the example keys change.",
        12,
        GRAY,
    )
    for n, (axis, caption) in enumerate([("u", "Opposite signs"), ("w", "Same sign")]):
        x0 = 0.041 + n * 0.487
        center = x0 + 0.215
        label(
            fig,
            center,
            0.782,
            f"Examples distinguish the {axis} coordinate",
            13.2,
            INK,
            True,
            "center",
        )
        ax = fig.add_axes((x0, 0.193, 0.43, 0.558), aspect="equal")
        ax.set(xlim=(-1.51, 1.51), ylim=(-1.36, 1.36))
        ax.axis("off")
        c = 1 / sqrt(2)
        ax.add_patch(Circle((0, 0), 1, fill=False, color="#98acbb", lw=1.3))
        ax.add_patch(
            Rectangle(
                (-c, -c),
                2 * c,
                2 * c,
                fill=False,
                color="#9bafbf",
                ls=(0, (3, 3)),
                lw=1.1,
            )
        )
        ax.plot([-1, 1], [0, 0], lw=1, color=PALE)
        ax.plot([0, 0], [-1, 1], lw=1, color=PALE)
        ax.plot([-c, c], [c, c], color=BLUE, lw=3)
        ax.text(
            0,
            c - 0.165,
            "Fixed pair",
            color=BLUE,
            ha="center",
            va="center",
            fontsize=11.2,
            weight="bold",
        )
        for j, (u, w) in enumerate(ANCHORS):
            sign = (u, w)[n]
            t = {1: "X X", 0: "X Y", -1: "Y Y"}[sign]
            col = {1: GREEN, 0: GRAY, -1: RUST}[sign]
            ax.scatter(
                [u],
                [w],
                s=117,
                marker="s",
                zorder=3,
                edgecolor="white",
                facecolor=col,
                lw=1.4,
            )
            ax.text(
                u * 1.25,
                w * 1.231,
                t,
                fontsize=12,
                weight="bold",
                color=col,
                ha="center",
                va="center",
            )
        for k, (u, w) in enumerate(CORNERS):
            ax.add_patch(
                Circle(
                    (c * u, c * w),
                    0.113,
                    fc=BLUE if k < 2 else "white",
                    ec=BLUE if k < 2 else GRAY,
                    lw=1.3,
                    zorder=4,
                )
            )
            ax.text(
                c * u,
                c * w,
                str(k),
                ha="center",
                va="center",
                fontsize=11.3,
                weight="bold",
                color="white" if k < 2 else GRAY,
                zorder=5,
            )
        ax.text(
            0.05,
            0.022,
            "+u  →     +w  ↑",
            transform=ax.transAxes,
            color=GRAY,
            ha="left",
            va="center",
            fontsize=10.4,
        )
        prediction = "Y, X" if n == 0 else "X, X"
        label(
            fig,
            center,
            0.150,
            f"{caption}   ·   predicted answers for points 1, 0 are {prediction}",
            11.6,
            BLUE,
            True,
            "center",
        )
    label(
        fig,
        0.045,
        0.051,
        "Squares show answer counts for each example key. Numbered circles are unseen queries. One assignment and key order shown.",
        10.7,
        GRAY,
    )
    save(fig, dest / "setup.png")


def guide(ax, vertical):
    coord = ax.yaxis if vertical else ax.xaxis
    coord.set_major_locator(MaxNLocator(6))
    coord.grid(color=PALE, linewidth=0.9)
    (ax.axhline if vertical else ax.axvline)(0, color=GRAY, lw=1)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelcolor=INK, labelsize=10.4, pad=6)
    ax.set_axisbelow(True)


def estimate(ax, row, pos, color, marker, vertical=True):
    val, lo, hi = [float(row[k]) for k in ("mean", "low", "high")]
    x, y = (pos, val) if vertical else (val, pos)
    ends, fixed = [lo, hi], [pos, pos]
    px, py = (fixed, ends) if vertical else (ends, fixed)
    ax.plot(px, py, lw=2.1, c=color, solid_capstyle="round", zorder=3)
    ax.plot(x, y, marker=marker, ms=5.1, color=color, mew=0.7, mec="white", zorder=4)


def profiles(path, dest):
    fig = plt.figure(figsize=(13, 6.6))
    points = read(path, "ring")
    intervals = {(r["q"], r["bank"], r["measure"]): r for r in read(path, "gates")}
    label(
        fig,
        0.042,
        0.928,
        "How strongly does the example mapping move the output?",
        19,
        bold=True,
    )
    label(fig, 0.042, 0.867, "Query gap", 11.6, GRAY)
    for j, (q, color, marker) in enumerate(GAPS):
        x = 0.141 + 0.12 * j
        fig.add_artist(
            plt.Line2D(
                [x],
                [0.867],
                transform=fig.transFigure,
                marker=marker,
                color=color,
                ms=6,
                lw=0,
            )
        )
        label(
            fig,
            x + 0.014,
            0.867,
            "1 token" if q == "1" else "4 tokens",
            11.6,
            color,
            True,
        )
    label(
        fig,
        0.434,
        0.867,
        "Points show means. Bars show 95% resampling intervals over 96 planes.",
        11.3,
        GRAY,
    )
    left = fig.add_axes([0.083, 0.251, 0.433, 0.47])
    right = fig.add_axes([0.675, 0.251, 0.279, 0.47])
    guide(left, True)
    guide(right, False)
    left.set_title(
        "Response F at the eight input points",
        fontsize=13.6,
        loc="left",
        weight="bold",
        pad=16,
        color=INK,
    )
    right.set_title(
        "Contrast across unseen points",
        fontsize=13.6,
        loc="left",
        weight="bold",
        pad=16,
        color=INK,
    )
    for j, (q, color, marker) in enumerate(GAPS):
        region = [r for r in points if r["q"] == q]
        for i, r in enumerate(region):
            estimate(left, r, i + (0.105 if j else -0.105), color, marker)
            if j or r["familiar"] == "0":
                continue
            left.axvspan(i - 0.47, i + 0.47, color="#eef3f6", zorder=-2)
        for i, (k, b) in enumerate(
            (("map", "A"), ("map", "B"), ("D", "A"), ("D", "B"))
        ):
            estimate(
                right,
                intervals[q, b, k],
                i + (0.135 if j else -0.135),
                color,
                marker,
                False,
            )
    signs = {"1": "+", "0": "0", "-1": "−"}
    left.set_xticks(
        range(8),
        [signs[r["active_sign"]] + " " + signs[r["other_sign"]] for r in region],
    )
    left.set_xlim(-0.5, 7.5)
    left.set_xlabel(
        "Coordinate signs   (example axis, other axis)",
        labelpad=11,
        fontsize=11,
        color=GRAY,
    )
    left.set_ylabel("Response  /  nats", labelpad=8, fontsize=11, color=GRAY)
    right.set_ylim(3.55, -0.55)
    right.set_yticks(
        range(4),
        ["J   /   bank A", "J   /   bank B", "D   /   bank A", "D   /   bank B"],
    )
    right.axhline(1.5, color=PALE, lw=1.1, zorder=-1)
    right.set_xlabel("Signed contrast  /  nats", labelpad=11, fontsize=11, color=GRAY)
    right.margins(x=0.12)
    label(
        fig,
        0.042,
        0.075,
        "Shading indicates keys used in the examples. The four unshaded points enter J. D subtracts the larger absolute control within each frame.",
        10.7,
        GRAY,
    )
    save(fig, dest / "profiles.png")


def vertices(rows):
    values = {}
    for r in rows:
        for j, v in enumerate(("left", "right"), 1):
            point = int(r[v])
            k = (r["q"], r["plane"], r["axis"], point)
            sign = CORNERS[point][0 if r["axis"] == "u" else 1]
            values.setdefault(k, []).append(
                (float(r[f"A{j}"]), float(r[f"B{j}"]), sign)
            )
    if len(values) != 1536 or any(len(v) != 2 or v[0] != v[1] for v in values.values()):
        raise ValueError("two identical copies of each corner required")
    return {k: v[0] for k, v in values.items()}


def banks(path, dest):
    # Each vertex contributes to two different edges. Display it just once per axis.
    vals = vertices(read(path, "pairs"))
    fig = plt.figure(figsize=(12.5, 7.3))
    label(
        fig,
        0.044,
        0.936,
        "Does the response follow the same input into new contexts?",
        18.7,
        bold=True,
    )
    label(fig, 0.044, 0.873, "Corner sign on the example axis", 11.4, GRAY)
    for j, (color, marker, name) in enumerate(
        ((GREEN, "o", "Positive"), (RUST, "^", "Negative"))
    ):
        x = 0.351 + 0.127 * j
        fig.add_artist(
            plt.Line2D(
                [x],
                [0.873],
                transform=fig.transFigure,
                marker=marker,
                color=color,
                ms=6,
                lw=0,
            )
        )
        label(fig, x + 0.014, 0.873, name, 11.4, color, True)
    label(
        fig,
        0.6,
        0.873,
        "Shading marks |median F| below 0.10 in either bank.",
        11.0,
        GRAY,
    )
    limit = 1.07 * max(0.18, max(max(abs(x), abs(y)) for x, y, _ in vals.values()))
    for n, q in enumerate(("1", "4")):
        points = [v for k, v in vals.items() if k[0] == q]
        ax = fig.add_axes((0.061 + 0.465 * n, 0.208, 0.418, 0.542), aspect="equal")
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.spines[:].set_visible(False)
        ax.xaxis.set_major_locator(MaxNLocator(6))
        ax.yaxis.set_major_locator(MaxNLocator(6))
        ax.set_axisbelow(True)
        ax.grid(color=PALE, lw=0.8)
        ax.tick_params(length=0, pad=6, labelsize=10.4, labelcolor=INK)
        ax.axvspan(-0.1, 0.1, color="#ecf1f5", zorder=-2)
        ax.axhspan(-0.1, 0.1, color="#ecf1f5", zorder=-2)
        ax.axhline(0, color=GRAY, lw=0.9)
        ax.axvline(0, color=GRAY, lw=0.9)
        ax.plot(
            [-limit, limit], [-limit, limit], ls=(0, (4, 4)), color="#687d89", lw=0.9
        )
        for sign, color, marker in ((1, GREEN, "o"), (-1, RUST, "^")):
            xs, ys = zip(*((x, y) for x, y, s in points if s == sign), strict=True)
            ax.scatter(
                xs,
                ys,
                s=14 if sign == 1 else 18,
                c=color,
                marker=marker,
                lw=0,
                alpha=0.52,
                zorder=3,
            )
        ax.set_title(
            ("1 token" if q == "1" else "4 tokens") + " in the query gap",
            loc="left",
            color=INK,
            fontsize=13.7,
            pad=14,
            weight="bold",
        )
        ax.set_xlabel(
            "Bank A   /   median F in nats", fontsize=11.2, labelpad=9, color=GRAY
        )
        ax.set_ylabel(
            "Bank B   /   median F in nats", fontsize=11.2, labelpad=9, color=GRAY
        )
    label(
        fig,
        0.044,
        0.045,
        "Each panel contains 96 planes × 4 corners × 2 axes. All 768 comparisons are shown before testing controls, magnitudes or token identities.",
        10.5,
        GRAY,
    )
    save(fig, dest / "banks.png")


if __name__ == "__main__":
    arrangement(HERE)
    profiles(HERE / "data", HERE)
    banks(HERE / "data", HERE)
