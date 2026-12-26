"""Post hoc paired counts. Did an unchanged small query become a correct doublet?"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_reuse as d
import source_groups as groups
import audit07
import score07
from plan_reuse import require

COMPARE = (
    "wide_read",
    "wide_turn",
    "wide_next",
    "wide_broken",
    "wide_strongest",
    "wide_truth",
    "word_read",
)
TOKENIZER = "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"


def extract(folder):
    info = {z["trial"]: z for z in audit07.rows(folder, "labels") if z["arm"] == "map"}
    data = defaultdict(dict)
    for z in audit07.rows(folder, "output"):
        tid = z["trial"]
        key = z["method"]
        if tid not in info or key not in (*COMPARE, "small_read"):
            continue
        row = info[tid]
        score = audit07.count(
            float(z["lo_p"]),
            float(z["lo_n"]),
            int(z["top_p"]),
            int(z["top_n"]),
            int(row["X"]),
            int(row["Y"]),
            int(row["polarity"]),
            1,
        )
        require(key not in data[tid], "duplicate comparison")
        data[tid][key] = score
    require(
        len(info) == 3072
        and data.keys() == info.keys()
        and all(len(items) == 1 + len(COMPARE) for items in data.values()),
        "missing trials",
    )
    return info, data


def transitions(group, info, data):
    bins = defaultdict(Counter)
    touched = defaultdict(set)
    positives = defaultdict(set)
    for tid, summary in data.items():
        small = summary["small_read"]
        i = int(info[tid]["plane"])
        style = info[tid]["style"]
        types = ["all", "silent" if small["silent"] else "other"]
        if small["silent"]:
            types.append("silent_hit" if small["hit"] else "silent_miss")
        if small["both_top"]:
            types.append("both_top")
        for cat in ("total", group[i]):
            for part in types:
                for key in COMPARE:
                    idx = (cat, style, part, key)
                    touched[idx].add(i)
                    bins[idx].update(summary[key])
                    if summary[key]["both_top"]:
                        positives[idx].add(i)
    for cat in ("total", *groups.TYPES):
        for style in d.STYLES:
            for key in COMPARE:

                def get(name):
                    return bins.get((cat, style, name, key), Counter())

                require(
                    get("all") == get("silent") + get("other")
                    and get("silent") == get("silent_hit") + get("silent_miss"),
                    "partition",
                )
    return [
        dict(
            source=z[0],
            style=z[1],
            small_read=z[2],
            action=z[3],
            groups=len(touched[z]),
            groups_both_top=len(positives[z]),
            **value,
        )
        for z, value in sorted(bins.items())
    ]


def surface(out, tokenizer=None):
    cases = json.loads((d.HERE / "audit/cases.json").read_bytes())
    ids = set()
    words = {
        (int(z["plane"]), z["method"]): (int(z["plus"]), int(z["minus"]))
        for z in audit07.rows(d.PREPARED, "chosen")
    }
    for row in cases.values():
        ids.update(words[row["plane"], "read"])
        for v in row["modes"].values():
            ids.update([v[k] for k in ("top_p", "top_n", "X", "Y")])
    if tokenizer is not None:
        from tokenizers import Tokenizer

        require(
            hashlib.sha256(tokenizer.read_bytes()).hexdigest() == TOKENIZER, "tokenizer"
        )
        tk = Tokenizer.from_file(str(tokenizer))
        table = {str(k): tk.decode([k]) for k in sorted(ids)}
    else:
        table = json.loads((d.HERE / "audit/surfaces.json").read_bytes())
    require(set(map(int, table)) == ids, "tokens")
    with (out / "surfaces.json").open("xb") as fp:
        fp.write(d.r.d.encode(table))


def report(out, tokenizer=None):
    states = {
        int(z["plane"]): z["status"] for z in audit07.rows(d.HERE / "audit", "source")
    }
    info, data = extract(d.DATA)
    score07.write(out / "transitions.csv", transitions(states, info, data))
    surface(out, tokenizer)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--tokenizer", type=Path)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    report(args.out, args.tokenizer)
