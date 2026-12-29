"""Two isolated scoring stages, sharing the unchanged LRC-06c estimator and tests."""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_transfer as a
import estimate_rot
import score_rot
from plan_transfer import d, p, r, require
from stats06 import avg, interval

FIELDS = ("A_cos", "B_cos", "A_advantage", "B_advantage")


def differences(original, paired, draws=20000):
    require(len(original) == len(paired) == 96, "records")
    contrasts = []
    for i, (lft, rgt) in enumerate(zip(original, paired, strict=True)):
        require(
            i == int(lft["plane"]) == int(rgt["plane"])
            and lft["eligible"] == rgt["eligible"],
            "pairing",
        )
        contrasts.append([float(rgt[k]) - float(lft[k]) for k in FIELDS])
    rng = random.Random(206075000)
    slots = [[] for _ in FIELDS]
    for _ in range(draws):
        sample = rng.choices(contrasts, k=96)
        for col, values in zip(slots, zip(*sample, strict=True), strict=True):
            col.append(avg(values))
    result = {
        name: dict(mean=avg(vals), ci95=interval(sample))
        for name, vals, sample in zip(
            FIELDS, zip(*contrasts, strict=True), slots, strict=True
        )
    }
    return dict(
        seed=206075000,
        draws=draws,
        estimates=result,
        supported=all(z["ci95"][0] > 0 for z in result.values()),
    )


def read(file):
    with file.open("r", encoding="ascii", newline="") as fp:
        return list(csv.DictReader(fp))


def estimate(raw, out, plans):
    for name in a.PANELS:
        (out / name).mkdir(exist_ok=True, parents=True)
        dst = out / name / "estimates.csv"
        estimate_rot.extract(raw / name, dst, plans[name])
        print(name, p.base.digest(dst))


def score(raw, out, plans, draws=20000):
    old = r.HERE / "data"
    for file in ("solo.csv", "targets.csv"):
        require(
            (raw / "paired" / file).read_bytes() == (old / file).read_bytes(),
            "matched labels",
        )
    run = json.loads((raw / "run.json").read_bytes())
    summary = {}
    for name in a.PANELS:
        require(
            p.base.digest(raw / name / "run.json") == run["sha256"][name + "/run.json"],
            "panel receipt",
        )
        dst = out / name
        result = score_rot.score(
            raw / name, dst / "estimates.csv", dst, plans[name], draws
        )
        summary[name] = result["supported"]
    change = differences(
        read(old / "groups.csv"), read(out / "paired/groups.csv"), draws
    )
    with (out / "change.json").open("xb") as fp:
        fp.write(d.encode(change))
    print("Panel gates", summary, "Paired change", change)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=("estimate", "score"))
    cli.add_argument("raw", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    function = estimate if args.step == "estimate" else score
    function(args.raw, args.out, a.manifest())
