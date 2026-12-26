"""Count sign recovery among components with identical decisions at both endpoints."""

import argparse
import itertools
import json
import sys
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "rotation"))
import estimate_rot as est
from estimate_rot import r, p, require
import score_rot
import analyze06


def identical(left, right, top_p, top_n):
    return (left > 0 and right > 0 or left < 0 and right < 0) and top_p == top_n


def states(folder):
    masks = est.word_mask(folder)
    unchanged = {}
    for (i, f, arm, m, o, j), raw in est.read(folder, "pairs.csv", r.PAIRS):
        if j == r.DIM or not masks[i, j]:
            continue
        x, y, a, b = raw
        unchanged.setdefault((i, j, arm), []).append(
            identical(float(x), float(y), int(a), int(b))
        )
    samples = {}
    for i, j in itertools.product(range(r.N), range(r.DIM)):
        if not masks[i, j]:
            continue
        panels = [unchanged[i, j, arm] for arm in r.ARMS]
        require(all(len(z) == 32 for z in panels), "missing decisions")
        samples[i, j] = int(all(panels[0])) + int(all(map(all, panels)))
    return samples


def aggregate(folder, name):
    decision = json.loads((folder / "decision.json").read_bytes())
    measures = est.load_weights(folder / "estimates.csv")
    truth = score_rot.truth(folder)
    levels = states(folder)
    for k, target in enumerate(("eligible", "map_same", "map_split_same")):
        selected = [(i, j) for (i, j), val in levels.items() if val >= k]
        info = dict(
            panel=name,
            subset=target,
            n=len(selected),
            planes=len({i for i, j in selected}),
        )
        correct = {}
        for bank in p.BANKS:
            for arm in r.ARMS:
                hits = set()
                gs = []
                for i, j in selected:
                    flag, g, _, pole = measures[i, bank, arm][j]
                    require(flag, "masked")
                    if pole and pole == est.sign(truth[i, "d"][j]):
                        hits.add((i, j))
                    gs.append(abs(g))
                if arm == "map":
                    correct[bank] = hits
                    info[bank + "_median_abs_G"] = median(gs) if gs else ""
                info[bank + "_" + arm] = len(hits)
        info["both"] = len(correct["A"] & correct["B"])
        if k == 0:
            counts = decision["extra_counts"]
            require(
                info["n"] == decision["eligible"]
                and info["both"] == counts["both"]
                and all(info[b + "_map"] == counts[b + "_hits"] for b in p.BANKS),
                "full panel",
            )
        yield info


def write(out):
    rows = []
    for folder, label in [
        (r.HERE / "data", "original"),
        (HERE / "data/paired", "paired"),
        (HERE / "data/new", "new"),
    ]:
        rows.extend(aggregate(folder, label))
    analyze06.save(out, rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    write(cli.parse_args().out)
