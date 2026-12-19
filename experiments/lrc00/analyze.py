from pathlib import Path
import pandas as pd
import numpy as np

data = Path("data")
a = pd.concat(pd.read_csv(p) for p in sorted(data.glob("*_paired.csv")))
a["rel"] = a.net_shift / a.input_norm.replace(0, np.nan)
a["path_rel"] = a.path / a.input_norm.replace(0, np.nan)
a["ang_rms"] = np.sqrt((a["angular_0_0.01"] ** 2 + a["angular_1_0.01"] ** 2) / 2)
a["ang_discrepancy"] = abs(a["angular_0_0.01"] / a["angular_0_0.005"] - 1)
cols = [
    "js0",
    "js_solo",
    "js_bos",
    "overlap10",
    "rel",
    "path_rel",
    "ang_rms",
    "ang_discrepancy",
    "entropy",
    "peak",
]
b = (
    a.groupby(["step", "family", "condition", "r"], sort=False)[cols]
    .median()
    .reset_index()
)
b.to_csv("medians.csv", index=False)
print(
    b.query("step==143000 and family=='iso' and condition!='bos'")
    .round(5)
    .to_string(index=False)
)
print(
    b.query("family=='iso' and condition=='solo' and r in ['1','100','1000']")
    .round(5)
    .to_string(index=False)
)
