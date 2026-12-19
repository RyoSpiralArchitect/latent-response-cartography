from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update(
    {
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#ccd3d9",
        "xtick.color": "#344454",
        "ytick.color": "#344454",
        "text.color": "#152b40",
        "axes.labelcolor": "#344454",
    }
)
blue, red, ink = "#007d79", "#ca582f", "#152b40"
fig, axs = plt.subplots(1, 3, figsize=(14, 5.25))
fig.subplots_adjust(left=0.054, bottom=0.22, right=0.977, top=0.72, wspace=0.31)
fig.text(
    0.032,
    0.93,
    "LRC  /  00      PYTHIA–70M      •      EXPLORATORY PILOT",
    color=blue,
    weight="bold",
    size=10,
)
fig.text(
    0.032,
    0.837,
    "What changes when the largest direction moves?",
    fontsize=22,
    weight="bold",
)
for ax, title in zip(
    axs,
    ["01    Training trajectory", "02    Prefix identity", "03    Activation exchange"],
):
    ax.set_title(title, loc="left", size=13, weight="bold", pad=16)
    ax.grid(axis="y", color="#e5ebee")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
a = pd.concat(pd.read_csv(p) for p in Path("data").glob("*layers.csv"))
a = a.query("family=='iso' and r=='1' and layer==3")
ax = axs[0]
for cond, c, label in [("solo", blue, "Single input"), ("bos", red, "BOS + input")]:
    b = a[a.condition == cond].sort_values("step")
    ax.plot(range(len(b)), b.centered_pr, "o-", color=c, label=label, lw=2.3)
ax.set_xticks(range(len(b)), [str(i // 1000) + "k" if i else "0" for i in b.step])
ax.set_xlabel("Training step  /  equally spaced samples", labelpad=9)
ax.set_ylabel("Centered participation ratio", labelpad=7)
ax.set_ylim(0, 55)
ax.legend(frameon=False, loc="center left", fontsize=9)
ax = axs[1]
a = pd.read_csv("data/prefix.csv").query("layer==3 and (gap==1 or cond=='solo')")
for i, (kind, label) in enumerate(
    zip(
        ["solo", "zero", "random_fixed", "token", "bos"],
        ["None", "Zero", "Noise", "Token", "BOS"],
    )
):
    z = a[a.cond == kind].centered_pr.values
    ax.scatter(
        i + np.random.default_rng(i).uniform(-0.14, 0.14, len(z)),
        z,
        c=red if i == 4 else blue,
        s=18,
        alpha=0.72,
    )
    ax.plot([i - 0.22, i + 0.22], [np.median(z)] * 2, color=ink, lw=2)
ax.set_xticks(range(5), ["None", "Zero", "Noise", "Token", "BOS"])
ax.set_ylim(-2, 55)
ax.set_xlabel("Fixed prefix  /  4 batches per condition", labelpad=9)
ax.set_ylabel("Centered participation ratio", labelpad=6)
ax = axs[2]
a = pd.read_csv("data/swap.csv").query("condition=='solo'")
for mode, c, label in [
    ("pc1", blue, "PC1 only"),
    ("rest", red, "All other directions"),
]:
    y = a[a["mode"] == mode].groupby("t").js_a
    ax.fill_between(
        y.median().index.to_numpy(),
        y.quantile(0.25).to_numpy(),
        y.quantile(0.75).to_numpy(),
        color=c,
        alpha=0.12,
    )
    ax.plot(y.median(), "o-", color=c, lw=2.3, label=label, ms=4)
ax.set_ylim(-0.02, 0.64)
ax.legend(frameon=False, loc="upper left", fontsize=9)
ax.set_xlabel("Fraction of A → B displacement applied", labelpad=9)
ax.set_ylabel("JS from original output A (nats)", labelpad=6)
fig.text(
    0.032,
    0.06,
    "Layer 3 after residual update.   01–02   64 isotropic directions per batch at r = 1. Token: 32 fixed vocabulary IDs.   03   Median and IQR over 256 token pairs, FP32.",
    size=9,
    color="#4f6270",
)
fig.savefig("LRC00.png", dpi=150)
