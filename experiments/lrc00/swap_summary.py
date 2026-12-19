import pandas as pd

a = pd.read_csv("data/swap.csv")
a["closer_a"] = a.js_a < a.js_b
a["kept_a"] = a.top == a.top_a
a["took_b"] = a.top == a.top_b
b = a.groupby(["condition", "mode", "t"]).agg(
    n=("ratio", "size"),
    med_ratio=("ratio", "median"),
    med_ab=("js_ab", "median"),
    med_a=("js_a", "median"),
    med_b=("js_b", "median"),
    closer_a=("closer_a", "sum"),
    kept_a=("kept_a", "sum"),
    took_b=("took_b", "sum"),
)
b.to_csv("swap_summary.csv")
print(b.iloc[::4].round(5).to_string())
print(
    a.groupby(["condition", "mode", "pair"]).closer_a.all().groupby(level=[0, 1]).sum()
)
