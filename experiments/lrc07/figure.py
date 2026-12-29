"""Rebuild the figures from the released tables with Matplotlib 3.10.6."""

import csv
import json
from pathlib import Path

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
FAINT = "#9bb6c6"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.2,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        **{"axes.spines." + k: False for k in ("top", "right", "left", "bottom")},
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "axes.titlelocation": "left",
        "axes.titleweight": "bold",
        "axes.titlepad": 14,
        "axes.titlecolor": INK,
    }
)


def table(path):
    with (HERE / path).open(encoding="ascii", newline="") as fp:
        return list(csv.DictReader(fp))


def doc(path):
    return json.loads((HERE / path).read_bytes())


def text(fig, x, y, s, size=10, color=MUTED, bold=False):
    fig.text(
        x,
        y,
        s,
        size=size,
        weight="bold" if bold else "regular",
        color=color,
        ha="left",
        va="center",
    )


def title(fig, tag, name, detail):
    text(fig, 0.047, 0.945, tag, 10, TEAL, True)
    text(fig, 0.047, 0.875, name, 20, INK, True)
    text(fig, 0.047, 0.815, detail, 10.8)
    fig.add_artist(plt.Line2D([0.047, 0.953], [0.78, 0.78], color=GRID, linewidth=1))


def questions():
    single = {
        key: doc(folder + "/decision.json")
        for key, folder in (("L", "data"), ("U", "marked"))
    }
    mirror = doc("contrast.json")["eight"]
    fig = plt.figure(figsize=(12, 6.6))
    title(
        fig,
        "LRC   /   07a     •     CONTINUOUS QUERIES",
        "How much can the observer change?",
        "The same 96 groups are scored three ways. All 14 groups without a direction stay in each denominator.",
    )
    cases = ["LL", "UL", "LU", "UU"]
    descriptions = ["L  •  L", "U  •  L", "L  •  U", "U  •  U"]
    text(fig, 0.046, 0.712, "Source", 9, INK, True)
    text(fig, 0.046, 0.683, "and marker", 9, INK, True)
    for k, (metric, head, detail) in enumerate(
        (
            ("native", "One query", "Binary choice, 3,072 queries"),
            ("paired", "Two queries", "Unknown mapping, 1,536 lists"),
            ("eight", "Eight queries", "With relative flips, 384 sets"),
        )
    ):
        left = 0.158 + k * 0.277
        ax = fig.add_axes([left, 0.235, 0.231, 0.403])
        text(fig, left, 0.713, head, 13, INK, True)
        text(fig, left, 0.678, detail, 9.5)
        ax.set_ylim(-0.5, 3.55)
        ax.set_xlim(0.29, 0.98)
        ax.set_xticks([0.3, 0.5, 0.7, 0.9])
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_yticks(
            [3, 2, 1, 0], labels=descriptions if k == 0 else [""] * 4, fontweight="bold"
        )
        ax.set_axisbelow(True)
        ax.grid(axis="x", c=GRID)
        ax.axvline(0.5, lw=1.3, ls=(0, (3, 3)), color=ORANGE)
        for j, key in enumerate(cases):
            source, mark = key
            color = TEAL if source == "U" else BLUE
            y = 3 - j
            result = mirror[key] if metric == "eight" else single[mark][source][metric]
            measure = {"native": "binary", "paired": "decoded", "eight": "read"}[metric]
            row = result["estimates"][measure]
            v = row["estimate"]
            low, high = row["ci95"]
            ax.plot([low, high], [y, y], c=color, lw=3.0, solid_capstyle="round")
            ax.scatter(
                [v],
                [y],
                s=75,
                zorder=3,
                linewidth=2,
                edgecolor=color,
                facecolor=color if result["supported"] else "white",
            )
            ax.text(
                v,
                y + 0.265,
                f"{100 * v:.1f}%",
                color=color,
                weight="bold",
                ha="center",
                va="center",
                size=10,
            )
        ax.axhline(1.5, lw=1, c=GRID)
    text(fig, 0.046, 0.147, "●  All criteria met", 10, TEAL, True)
    text(fig, 0.24, 0.147, "○  Withheld", 10, BLUE, True)
    text(
        fig,
        0.39,
        0.147,
        "Bars are 95% intervals over groups. The dashed line marks 50%.",
        10,
    )
    text(
        fig,
        0.046,
        0.086,
        "The first letter identifies the source inventory. The second identifies the recurring marker used at test.",
        10,
    )
    text(
        fig,
        0.046,
        0.047,
        "L uses lower-case fragments. U uses tokens with a leading space and an initial capital.",
        10,
    )
    fig.savefig(HERE / "queries.png", dpi=165)
    plt.close(fig)


def words():
    base = "words/data/apply/"
    data = {z["method"]: z for z in table(base + "summary.csv") if z["arm"] == "map"}
    result = doc(base + "decision.json")
    fig = plt.figure(figsize=(12.7, 6.9))
    title(
        fig,
        "LRC   /   07b     •     TOKEN-ONLY EVALUATION",
        "From a small contrast to a literal query",
        f"One delimiter selected on 32 groups ({result['style']}). The following results use 96 separate groups and new examples.",
    )
    methods = ["near", "split", "blind", "unmasked", "literal", "oracle"]
    labels = [
        "Near pair",
        "Inconsistent",
        "Fixed",
        "All probes",
        "Literal keys",
        "True pair",
    ]
    for k, (key, n, head, detail) in enumerate(
        (
            ("exact", 96, "Pair and orientation", "Correct selections out of 96"),
            ("binary", 3072, "Binary choice", "Correct answers out of 3,072"),
            ("top", 3072, "Full-vocabulary top 1", "Correct leaders out of 3,072"),
        )
    ):
        left = 0.167 + k * 0.278
        ax = fig.add_axes([left, 0.223, 0.222, 0.414])
        text(fig, left, 0.713, head, 12.6, INK, True)
        text(fig, left, 0.678, detail, 9.5)
        ax.set_ylim(-0.55, 5.55)
        ax.set_xlim(0, 1.08)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_yticks(list(range(5, -1, -1)), labels=labels if k == 0 else [""] * 6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", c=GRID)
        ax.axhline(2.5, lw=1, c=GRID)
        for j, m in enumerate(methods):
            y = 5 - j
            if key == "exact" and m in ("blind", "oracle"):
                ax.text(
                    0.015,
                    y,
                    "Fixed by design" if m == "blind" else "Known by design",
                    size=9.6,
                    color=MUTED,
                    va="center",
                )
                continue
            count = int(data[m][key])
            v = count / n
            color = TEAL if j == 0 else BLUE if j < 3 else FAINT
            ax.barh(y, v, height=0.56, color=color)
            inside = v > 0.73
            ax.text(
                v - 0.027 if inside else v + 0.024,
                y,
                f"{count:,}",
                color="white" if inside else INK,
                size=10,
                va="center",
                ha="right" if inside else "left",
                weight="bold",
            )
    text(fig, 0.046, 0.142, "Near pair", 10.5, TEAL, True)
    text(
        fig,
        0.151,
        0.142,
        "Only close probes with the same isolated top token qualify. Abstentions use the fixed pair for evaluation.",
        10,
    )
    text(
        fig,
        0.046,
        0.092,
        "All probes include ineligible pairs. Literal keys use the actual tokens at calibration. True pair is a privileged reference.",
        10,
    )
    text(
        fig,
        0.046,
        0.045,
        "Every evaluation uses only token IDs and one unmodified next-token readout per question.",
        10,
    )
    fig.savefig(HERE / "words.png", dpi=165)
    plt.close(fig)


def replacement():
    source = {(z["method"], z["arm"]): z for z in table("words/data/apply/summary.csv")}
    data = {
        (z["kind"], z["method"], z["arm"]): z
        for z in table("projection/data/summary.csv")
    }
    decisions = doc("projection/data/decision.json")
    fig = plt.figure(figsize=(13, 7.3))
    title(
        fig,
        "LRC   /   07c     •     A NEW QUERY KEY",
        "What survives when the query key is absent?",
        "Keep the same 96 groups, demonstrations and prior decisions. Replace only the key in the final query.",
    )
    rows = [
        ("Original key", source["near", "map"], INK, None),
        ("Projection", data["projection", "near", "map"], TEAL, "projection"),
        ("Nearest neighbours", data["neighbor", "near", "map"], BLUE, "neighbor"),
        ("Next pair", data["projection", "shifted", "map"], MUTED, None),
        ("Fixed pair", data["projection", "blind", "map"], MUTED, None),
        ("Broken calibration", data["projection", "split", "map"], MUTED, None),
        ("Broken examples", data["projection", "near", "split"], MUTED, None),
    ]
    for k, (field, title1, den) in enumerate(
        [
            ("binary", "One query, two choices", 3072),
            ("top", "One query, top 1", 3072),
            ("rank", "Two-query decoding", 1536),
        ]
    ):
        ax = fig.add_axes((0.194 + k * 0.261, 0.238, 0.221, 0.41))
        ax.set_ylim(-0.6, 6.65)
        ax.set_xlim(0.0, 1.055)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="x", color=GRID, linewidth=0.7)
        ax.tick_params(labelsize=9.4)
        ax.set_yticks(range(6, -1, -1), [v[0] for v in rows] if not k else [])
        ax.axhline(3.5, color=GRID, lw=1)
        ax.set_title(title1, size=12.8, pad=24)
        text(
            fig,
            0.194 + k * 0.261,
            0.666,
            f"{den:,} " + ("pairs" if field == "rank" else "queries"),
            9.5,
        )
        for j, (_, record, color, kind) in enumerate(rows):
            x = int(record[field]) / den
            y = 6 - j
            if kind:
                lo, hi = decisions[kind][field]["estimates"][field]["ci95"]
                ax.plot(
                    (lo, hi),
                    (y, y),
                    lw=2.7,
                    color=color,
                    solid_capstyle="round",
                    zorder=2,
                )
            ax.scatter(
                [x],
                [y],
                s=40 if j < 3 else 30,
                color=color,
                edgecolor="white",
                lw=0.8,
                zorder=3,
            )
            offset, alignment = (0.066, "left") if x < 0.78 else (-0.065, "right")
            ax.text(
                x + offset,
                y,
                f"{x:.1%}",
                ha=alignment,
                va="center",
                size=9.8,
                color=color,
                weight="bold" if j < 3 else "normal",
            )
    text(
        fig,
        0.048,
        0.149,
        "Short bars show 95% intervals across groups for the two replacement methods. The four lower rows are controls for projection.",
        10,
    )
    text(
        fig,
        0.048,
        0.094,
        "With a free vocabulary, a correct answer competes with every other token. The success test compares paired controls and reversals.",
        10,
    )
    text(
        fig,
        0.048,
        0.046,
        "The right-hand panel requires both log odds and uses a separate rule. It cannot replace either one-query measure.",
        10,
    )
    fig.savefig(HERE / "replacement.png", dpi=165)
    plt.close(fig)


def reuse():
    result = doc("reuse/data/decision.json")
    rows = {
        (z["style"], z["mode"], z["method"]): z
        for z in table("reuse/data/summary.csv")
        if z["arm"] == "map"
    }
    fig = plt.figure(figsize=(13, 7.3))
    title(
        fig,
        "LRC   /   07d     •     THE ORIGINAL 96 ESTIMATES",
        "Do the recovered directions change the model’s choices?",
        "The same 06e directions enter both formats. All 19 groups without an estimate remain in the denominator.",
    )
    setups = [(m, s) for m in ("wide", "small", "word") for s in ("short", "padded")]
    label = {"wide": "Expanded", "small": "Close pair", "word": "Word key"}
    for k, (field, title1, den) in enumerate(
        [
            ("binary", "One query, two choices", 3072),
            ("leader", "One query, top 1", 3072),
            ("hit", "Two-query decoding", 1536),
        ]
    ):
        ax = fig.add_axes((0.20 + k * 0.257, 0.244, 0.191, 0.406))
        ax.set_ylim(-0.6, 5.6)
        ax.set_xlim(-0.025, 1.025)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="x", color=GRID, linewidth=0.7)
        ax.tick_params(labelsize=9.4)
        ax.set_yticks(
            range(5, -1, -1),
            ["  ·  ".join((label[m], s)) for m, s in setups] if not k else [],
        )
        for y in (1.5, 3.5):
            ax.axhline(y, color=GRID, lw=1)
        ax.set_title(title1, size=12.8, pad=24)
        text(
            fig,
            0.2 + k * 0.257,
            0.666,
            f"{den:,} " + ("pairs" if field == "hit" else "queries"),
            9.5,
        )
        for j, (mode, style) in enumerate(setups):
            est = result["settings"][style][mode]["estimates"][field + "_rate"]
            x = est["estimate"]
            low, high = est["ci95"]
            assert x == int(rows[style, mode, "read"][field]) / den
            ctrl = int(rows[style, mode, "turn"][field]) / den
            y = 5 - j
            color = TEAL if style == "short" else BLUE
            ax.plot(
                (low, high),
                (y + 0.075, y + 0.075),
                lw=2.6,
                color=color,
                solid_capstyle="round",
                zorder=2,
            )
            ax.scatter(
                [x], [y + 0.075], s=39, color=color, edgecolor="white", lw=0.8, zorder=3
            )
            ax.scatter(
                [ctrl],
                [y - 0.13],
                s=25,
                marker="D",
                edgecolor=ORANGE,
                facecolor="white",
                lw=1.35,
                zorder=3,
            )
            ax.text(
                1.055,
                y,
                f"{x:.1%}",
                ha="left",
                va="center",
                size=9.8,
                color=color,
                weight="bold",
            )
    text(fig, 0.048, 0.155, "●  Short", 10, TEAL, True)
    text(fig, 0.14, 0.155, "●  Padded", 10, BLUE, True)
    text(fig, 0.243, 0.155, "◇  Quarter turn", 10, ORANGE, True)
    text(
        fig,
        0.425,
        0.155,
        "Intervals cover the recovered direction only. Paired contrasts are in the report.",
        9.8,
    )
    text(
        fig,
        0.048,
        0.098,
        "Expanded and close queries use continuous inputs. Word keys use existing token IDs for the query. Every format has continuous example keys.",
        9.9,
    )
    text(
        fig,
        0.048,
        0.049,
        "Zero estimates use the same input twice. A tie counts as a miss for two-query decoding. The model still makes both one-query choices.",
        9.9,
    )
    fig.savefig(HERE / "reuse.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    questions()
    words()
    replacement()
    reuse()
