"""Show only the 65 points measured in all four orders in frame 0, group 0."""

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "lrc08b"))
from figures import plt, read, note, finish, INK, TEAL, MUTED, BORDER, ORANGE, GRAY


def draw(out):
    data = list(read(HERE, "grid"))
    fig = plt.figure(figsize=(11.5, 5.1))
    note(
        fig,
        0.035,
        0.925,
        "Two orders of the same twelve examples per target pair",
        18,
        INK,
        True,
    )
    note(
        fig,
        0.035,
        0.845,
        "Each mark shows one of the 65 common angles on the constant-radius arc. Within each pair, only the order changes.",
        10.5,
    )
    ax = fig.add_axes((0.232, 0.189, 0.64, 0.554))
    ax.set_xlim(0, 46)
    ax.set_ylim(-0.6, 4.2)
    ax.set_xticks(
        [1, 10, 20, 30, 40, 45], labels=["1°", "10°", "20°", "30°", "40°", "45°"]
    )
    ax.set_xlabel("Angle from the central axis", labelpad=7)
    ax.set_yticks([])
    center = float(next(r["angle"] for r in data if r["tick"] == "32768"))
    ax.axvspan(center - 0.32, center + 0.32, color=GRAY, lw=0)
    ax.text(
        center,
        3.98,
        "22.95°",
        va="center",
        ha="center",
        color=ORANGE,
        size=10,
        weight="bold",
    )
    ax.axhline(1.57, color=BORDER, lw=1)
    for trial, y in ((4346, 3.18), (5319, 2.38), (1987, 0.76), (1736, -0.04)):
        group = [r for r in data if int(r["trial"]) == trial]
        if len(group) != 65 or [int(r["tick"]) for r in group] != list(
            range(0, 65537, 1024)
        ):
            raise ValueError("common positions")
        for hit, mark, color in (("0", "_", MUTED), ("1", "o", TEAL)):
            xs = [float(r["angle"]) for r in group if r["success"] == hit]
            ax.scatter(
                xs,
                [y] * len(xs),
                s=29 if hit == "0" else 22,
                marker=mark,
                color=color,
                linewidths=1.2 if hit == "0" else 0,
            )
        fy = 0.189 + 0.554 * (y + 0.6) / 4.8
        note(fig, 0.198, fy, str(trial), 11, INK, True, "center")
        count = sum(int(r["success"]) for r in group)
        note(fig, 0.922, fy, f"{count} / 65", 11, TEAL, True, "center")
    note(fig, 0.034, 0.738, "Targets (+ / −)", 10)
    note(fig, 0.198, 0.738, "Trial", 10, align="center")
    note(fig, 0.922, 0.738, "Both correct", 10, align="center")
    note(fig, 0.034, 0.579, "GOOD / HEAD", 11, INK, True)
    note(fig, 0.034, 0.3, "HEAD / GOOD", 11, INK, True)
    note(fig, 0.035, 0.046, "●   Both targets rank first", 10, TEAL, True)
    note(fig, 0.325, 0.046, "−   At least one target does not rank first", 10, MUTED)
    note(
        fig,
        0.963,
        0.046,
        "LRC-08C   /   short   /   group 0, frame 0",
        9,
        MUTED,
        align="right",
    )
    finish(fig, out, "orders")


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
