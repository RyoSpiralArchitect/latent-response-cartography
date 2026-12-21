"""Post-measurement checks only. No filtering of the primary panel."""

import csv
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent))
from panel_analysis import CELLS, HERE, D, bootstrap, load, require, write


def audit(folder):
    base = HERE / "data"
    plan, data = load(base / "panel")
    scores = []
    variability = []
    extreme = set()
    for name, i, _ in plan:
        vals = []
        centers = []
        for m, o in CELLS:
            a, b, *ds = [data[name, i, m, o, q]["lo"] for q in ["a", "b", *D]]
            centers.append(median(ds))
            t = m * (a - b) / 2
            vals.append(t - m * (sum(ds[:4]) - sum(ds[4:])) / 8)

            def ok(d, a=a, b=b, m=m):
                return int(min(m * (a - d), -m * (b - d)) > 0)

            variability.append(
                dict(
                    panel=name,
                    block=i,
                    m=m,
                    o=o,
                    raw=ok(0),
                    both_negative=int(max(a, b) < 0),
                    aligned_positive=int(t > 0),
                    pc1_switch=int(m * a > 0 > m * data[name, i, m, o, "pc1"]["lo"]),
                    rest_switch=int(m * a > 0 > m * data[name, i, m, o, "rest"]["lo"]),
                    rel=ok(median(ds)),
                    individual_passes=sum(ok(d) for d in ds),
                    first_half=ok(median(ds[:4])),
                    second_half=ok(median(ds[4:])),
                )
            )
        if name == "primary":
            scores.append((i, sum(vals) / 4))
            if abs(sum(centers) / 4) > 100:
                extreme.add(i)
    write(folder / "donors.csv", variability)
    rows = []
    for tag in dict.fromkeys(r["panel"] for r in variability):
        sub = [r for r in variability if r["panel"] == tag]
        rows.append(
            dict(
                panel=tag,
                cells=len(sub),
                both_negative=sum(r["both_negative"] for r in sub),
                aligned_positive=sum(r["aligned_positive"] for r in sub),
                raw_and_pc1_switch=sum(r["raw"] * r["pc1_switch"] for r in sub),
                raw_and_rest_switch=sum(r["raw"] * r["rest_switch"] for r in sub),
                all_eight=sum(r["individual_passes"] == 8 for r in sub),
                some_only=sum(0 < r["individual_passes"] < 8 for r in sub),
                none=sum(r["individual_passes"] == 0 for r in sub),
                half_disagreement=sum(r["first_half"] != r["second_half"] for r in sub),
            )
        )
    write(folder / "donor_counts.csv", rows)
    keep = [v for i, v in scores if i not in extreme]
    lower, upper = bootstrap(keep)
    write(
        folder / "trimmed.csv",
        [
            dict(
                removed=" ".join(map(str, sorted(extreme))),
                n=len(keep),
                median=median(keep),
                lo=lower,
                hi=upper,
            )
        ],
    )
    with (base / "byte/prefix.csv").open() as f:
        rows = list(csv.DictReader(f))
    require(
        len(rows) == 48 and len({(r["head"], r["char"]) for r in rows}) == 48,
        "byte layout",
    )
    res = []
    for k in ["0", "1", "X", "A", "!", "ぁ", "丁", "Á"]:
        sub = [r for r in rows if k in (r["incomplete"], r["char"])]
        require(len(sub) == (24 if k in ("0", "1") else 8), "byte groups")
        for r in sub:
            require(
                abs(float(r["lo"]) - float(r["logp212"]) + float(r["logp25967"]))
                < 1e-9,
                "byte LO",
            )
        res.append(
            dict(
                group=k,
                n=len(sub),
                logp212=median(float(r["logp212"]) for r in sub),
                logp25967=median(float(r["logp25967"]) for r in sub),
                lo=median(float(r["lo"]) for r in sub),
                rank=median(int(r["rank212"]) for r in sub),
                beats_y=sum(float(r["lo"]) > 0 for r in sub),
                rank_one=sum(int(r["rank212"]) == 1 for r in sub),
            )
        )
    write(folder / "byte_counts.csv", res)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
