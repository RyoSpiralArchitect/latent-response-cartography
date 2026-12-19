import pandas as pd

a = pd.read_csv("data/pc_test.csv")
g = a.groupby(["family", "layer", "mode"])
b = g[["train_fraction", "axis", "axis_mass", "js"]].median()
b["test_fraction"] = g.pc2.sum() / g.dev2.sum()
b["top_kept"] = g.same_top.sum()
b.to_csv("pc_summary.csv")
print(b.query("mode!='identity'").round(5).to_string())
