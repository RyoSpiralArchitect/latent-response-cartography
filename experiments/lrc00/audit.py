import pandas as pd
import numpy as np
from pathlib import Path

df = pd.read_csv("data/double.csv")
f = pd.read_csv("data/swap.csv")
a = df[df.t == 1].copy()
a["near_a"] = a.js_a < a.js_b
a["same_a"] = a.top == a.top_a
a["same_b"] = a.top == a.top_b
print(a.groupby(["condition", "mode"])[["ratio", "js_a", "js_b", "js_ab"]].median())
print(a.groupby(["condition", "mode"])[["near_a", "same_a", "same_b"]].sum())
print(
    a.query("ratio>.5")
    .groupby(["condition", "mode"])[["near_a", "same_a", "same_b"]]
    .agg(["size", "sum"])
)
z = f[f.t == 1].reset_index(drop=True)
assert (
    z[["a", "b", "mode", "condition"]].values
    == a[["a", "b", "mode", "condition"]].values
).all()
print(
    "fp mismatch, nearest",
    np.sum((z.js_a < z.js_b).values != a.near_a.values),
    "top",
    np.sum(z.top.values != a.top.values),
)
print("min distance margin", abs(a.js_a - a.js_b).min())
print(
    "masked max",
    max(pd.read_csv(p).masked_max_abs.max() for p in Path("data").glob("*checks.csv")),
)
q = pd.concat(pd.read_csv(p) for p in Path("data").glob("*layers.csv"))
print(
    q.query("condition=='solo' and r=='1' and family=='iso'")
    .pivot(index="step", columns="layer", values="centered_pr")
    .round(3)
)
print(
    q.query("condition=='bos' and r=='1' and family=='iso'")
    .pivot(index="step", columns="layer", values="centered_pr")
    .round(3)
)
