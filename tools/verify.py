"""Recompute the LRC-00 descriptive claims from the archived CSVs. No model or packages."""

import csv
import hashlib
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1] / "experiments" / "lrc00"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def data(name, size):
    with (ROOT / "data" / (name + ".csv")).open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    require(len(rows) == size, f"row count: {name}")
    return rows


def check_archive():
    names = set()
    for line in (ROOT / "evidence.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(name not in names, name)
        names.add(name)
        require(
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest,
            f"evidence changed: {name}",
        )
    require(len(names) == 27, "evidence inventory")
    print(f"Checked {len(names)} files")


def geometry():
    expected = {
        0: (46.289, 47.300),
        1000: (39.667, 45.039),
        8000: (1.965, 47.836),
        32000: (1.098, 45.137),
        143000: (1.126, 44.356),
    }
    for step, target in expected.items():
        obs = data(f"{step}_paired", 5696)
        require(
            len({(r["family"], r["condition"], r["r"], r["i"]) for r in obs})
            == len(obs),
            f"paired sample keys {step}",
        )
        checks = data(f"{step}_checks", 13)
        require(
            all(float(r["masked_max_abs"]) < 0.002 for r in checks), "masked controls"
        )
        layer = data(f"{step}_layers", 534)
        pr = {
            r["condition"]: float(r["centered_pr"])
            for r in layer
            if r["family"] == "iso" and r["r"] == "1" and r["layer"] == "3"
        }
        got = tuple(round(pr[c], 3) for c in ("solo", "bos"))
        require(got == target, f"PR at step {step}: {got}")
        print(f"step {step:6}  PR solo / BOS   {got}")
    prefixes = data("prefix", 1752)
    for cond, gap, count, value in [
        ("solo", "", 4, 1.13),
        ("bos", "1", 4, 43.91),
        ("bos", "0", 4, 43.84),
        ("token", "1", 128, 1.06),
    ]:
        vals = [
            float(r["centered_pr"])
            for r in prefixes
            if (r["layer"], r["cond"], r["gap"]) == ("3", cond, gap)
        ]
        require(
            len(vals) == count and round(median(vals), 2) == value,
            f"prefix {cond} {gap}",
        )
    outlier = [
        float(r["centered_pr"])
        for r in prefixes
        if (r["layer"], r["token"], r["gap"]) == ("3", "13", "1")
    ]
    print(f"ID 13 across four batches   {min(outlier):.3f} .. {max(outlier):.3f}")
    pc = data("pc_test", 3072)
    require(
        all(
            round(float(r["train_fraction"]) * 100, 2) == 94.23
            for r in pc
            if r["layer"] == "3"
        ),
        "layer 3 PC1 explained variance",
    )
    require(
        all(float(r["js"]) < 1e-8 for r in pc if r["mode"] == "identity"),
        "identity patch",
    )
    return {r["token"] for r in obs + pc if r["token"]}


def exchange(used):
    def endpoint(name, size):
        rows = data(name, size)
        result = {
            (r["condition"], r["mode"], r["pair"]): r
            for r in rows
            if float(r["t"]) == 1
        }
        require(len(result) == 1024, "incomplete endpoint panel")
        return result

    fp32 = endpoint("swap", 9216)
    fp64 = endpoint("double", 2048)

    def near_a(r):
        return float(r["js_a"]) < float(r["js_b"])

    top_changes = 0
    for key, r in fp64.items():
        low = fp32[key]
        require(
            (r["a"], r["b"]) == (low["a"], low["b"]),
            "different pairs across precisions",
        )
        require(
            near_a(r) == near_a(low) == (key[1] == "pc1"), f"nearest endpoint {key}"
        )
        require(float(r["js_a"]) != float(r["js_b"]), "tied distances")
        top_changes += r["top"] != low["top"]
    require(top_changes == 1, "FP32 vs FP64 top-1")
    for mode, expected in [
        ("pc1", (0.01177, 0.40358, 211, 171, 4, 41)),
        ("rest", (0.41319, 0.00962, 34, 1, 173, 42)),
    ]:
        panel = [fp64["solo", mode, str(i)] for i in range(256)]
        ids = {r[k] for r in panel for k in ("a", "b")}
        require(len(ids) == 512 and not (ids & used), "held-out token overlap")
        diff = [r for r in panel if r["top_a"] != r["top_b"]]
        counts = [sum(r["top"] == r[k] for r in diff) for k in ("top_a", "top_b")]
        summary = (
            round(median(float(r["js_a"]) for r in panel), 5),
            round(median(float(r["js_b"]) for r in panel), 5),
            sum(r["top"] == r["top_a"] for r in panel),
            *counts,
            len(diff) - sum(counts),
        )
        require(summary == expected, f"{mode}: {summary}")
        require(
            sum(float(r["ratio"]) > 0.5 for r in panel) == 163, "geometric reversals"
        )
        require(
            round(median(float(r["ratio"]) for r in panel) * 100, 2) == 67.79,
            "distance share",
        )
        print(f"{mode:4}  JS to A/B, kept A, distinct-top pairs A/B/other  {summary}")
    print("FP32 vs FP64: 0 nearest-distribution changes, 1 top-1 change")


if __name__ == "__main__":
    check_archive()
    exchange(geometry())
