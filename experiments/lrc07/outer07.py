"""An independent recount of 07c, subgroup summaries and fixed literal examples."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit07 as a
from audit07 import need, rows, save

C = HERE / "projection"
B = HERE / "words"
KINDS = ("projection", "neighbor")
GROUPS = range(32, 128)
RUNNERS = ("near", "unmasked", "split", "literal", "blind", "oracle", "shifted")
FIELDS = {
    "pairs": "lists",
    "hit": "rank",
    "silent": "same",
    "both_top": "top_both",
    "leader": "top",
    "both": "both",
    "reverse": "reverse",
    "binary": "binary",
    "top_reverse": "top_reverse",
    "reversed_top": "reversed_top",
    "reversed_binary": "binary_reverse",
}
TOKENIZER = "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"


def nominal(i, f):
    def order(n):
        return hashlib.sha256(
            f"2026122705/{71000 + i}/1/split/{n}".encode("ascii")
        ).digest()

    return 1 if sorted(range(4), key=order)[f - 4] < 2 else -1


def trigrams(words):
    return {word[j : j + 3].lower() for word in words for j in range(len(word) - 2)}


def lookup(table, pair):
    return [table[str(key)] for key in pair]


def parse():
    inv = json.loads((B / "inventory.json").read_bytes())
    choices = a.independent_choices(B / "data/calibrate")
    groups = {
        (z["kind"], int(z["group"]), z["method"], z["arm"]): z
        for z in rows(C / "data", "groups")
    }
    queried = {
        (int(z["group"]), z["kind"], int(z["j"])): [int(z["first"]), int(z["second"])]
        for z in rows(C / "prepared", "queries")
    }
    counts = defaultdict(Counter)
    paired = {}
    for kind, source, file in (
        ("original", B / "data/apply", "test"),
        (KINDS[0], C / "data", KINDS[0]),
        (KINDS[1], C / "data", KINDS[1]),
    ):
        for z in rows(source, file):
            i, f, j, m, o = [int(z[k]) for k in ("group", "frame", "j", "m", "o")]
            arm = z["arm"]
            target, sign, _ = a.assignment(i)
            off = 16 * i + 2 * f
            x, y = inv["answers"][off : off + 2]
            truth = m * o * (1 if arm == "map" else nominal(i, f))
            odds = [float(z["pos"]), float(z["neg"])]
            top = [int(z["top_p"]), int(z["top_n"])]
            stop = 2 * j + 16 * i
            keys = (
                inv["keys"][stop : stop + 2]
                if kind == "original"
                else queried[i, kind, j]
            )
            for method in RUNNERS if kind != "original" else ("near",):
                if method == "oracle":
                    r, pos, order = 1, target, sign
                else:
                    r, pos, order = choices[
                        str(i), z["style"], "near" if method == "shifted" else method
                    ]
                    if method == "shifted":
                        pos = (pos + 1) % 8
                if j != pos:
                    continue
                actual = a.count(*odds, *top, x, y, truth, order)
                other = a.count(*odds, *top, x, y, truth, -order)
                actual["reversed_binary"] = other["binary"]
                counts[kind, i, method, arm].update(actual)
                if method == "near" and arm == "map":
                    idx = (kind, i, f, m, o)
                    need(idx not in paired, "duplicate cell")
                    paired[idx] = dict(
                        keys=keys[::order],
                        leaders=top[::order],
                        odds=odds[::order],
                        requested=[x, y][::truth],
                        returned=r,
                        index=pos,
                        order=order,
                    )
    need(
        len(paired) == 3 * 1536
        and len(groups) == len(KINDS) * len(GROUPS) * len(RUNNERS) * 2,
        "coverage",
    )
    old = {
        (int(z["group"]), z["arm"]): z
        for z in rows(B / "data/apply", "groups")
        if z["method"] == "near"
    }
    for idx, acc in sorted(counts.items()):
        kind, i, method, arm = idx
        ref = old.pop((i, arm)) if kind == "original" else groups.pop(idx)
        for key, dst in FIELDS.items():
            if kind == "original" and dst == "binary_reverse":
                continue
            need(acc[key] == int(ref[dst]), "independent " + str((idx, key)))
    need(not groups and not old, "all method totals")
    return inv, paired, counts


def examples(paired):
    # The additional two examples use the first matching raw row, with the original 07b list fixed.
    index = {
        k: tuple(v[t] for t in ("group", "frame", "m", "o"))
        for k, v in json.loads((B / "examples/examples.json").read_bytes()).items()
    }
    for (kind, *cell), d in paired.items():
        if kind != "projection":
            continue
        if d["leaders"] == d["requested"]:
            index.setdefault("projected_both", tuple(cell))
        if d["leaders"] == d["requested"][::-1]:
            index.setdefault("projected_reverse", tuple(cell))
    # Only for printing literal examples.
    sys.path.insert(0, str(B))
    import plan_words as w

    obj = w.manifest()
    out = {}
    for label, idx in index.items():
        i, f, m, o = idx
        before = w.stem(w.design(obj, i), f, ("map", m, o), "colon")
        out[label] = dict(
            group=i,
            frame=f,
            m=m,
            o=o,
            before=before,
            results={k: dict(paired[k, *idx]) for k in ("original", *KINDS)},
        )
    return out


def surfaces(out, examples, inv, paired, tokenizer):
    ids = set()
    for i in GROUPS:
        target = a.assignment(i)[0]
        offset = 16 * i + 2 * target
        ids.update(inv["keys"][offset : offset + 2])
        for kind in KINDS:
            ids.update(paired[kind, i, 4, 1, 1]["keys"])
    for z in examples.values():
        ids.update(z["before"])
        for d in z["results"].values():
            ids.update([*d["keys"], *d["leaders"], *d["requested"]])
    if tokenizer is not None:
        from tokenizers import Tokenizer

        need(
            hashlib.sha256(tokenizer.read_bytes()).hexdigest() == TOKENIZER, "tokenizer"
        )
        tk = Tokenizer.from_file(str(tokenizer))
        table = {str(i): tk.decode([i]) for i in sorted(ids)}
    else:
        table = json.loads((C / "audit/surfaces.json").read_bytes())
    need(set(map(int, table)) == ids, "surface count")
    for z in examples.values():
        z["text"] = "".join(lookup(table, z["before"]))
        for kind, d in z["results"].items():
            d["query_text"] = [q + ":" for q in lookup(table, d["keys"])]
            d["answers"] = lookup(table, d["requested"])
            d["top"] = lookup(table, d["leaders"])
            if kind != "original":
                need(set(d["keys"]).isdisjoint(z["before"]), "novel")
            if tokenizer is not None:
                for q, v in zip(d["query_text"], d["keys"], strict=True):
                    need(tk.encode(z["text"] + q).ids == z["before"] + [v, 27], "text")
    for name, value in (("surfaces", table), ("examples", examples)):
        with (out / (name + ".json")).open("x", encoding="ascii") as fp:
            json.dump(
                value, fp, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False
            )
            fp.write("\n")
    return table


def summarize(table, inv, paired, counts):
    summaries = defaultdict(Counter)
    used = defaultdict(set)
    panel = []
    for i in GROUPS:
        target, flip, _ = a.assignment(i)
        offset = 16 * i + 2 * target
        gold = inv["keys"][offset : offset + 2][::flip]
        grams = trigrams(lookup(table, gold))
        test = {k: paired[k, i, 4, 1, 1]["keys"] for k in KINDS}
        same = sum(x == y for x, y in zip(*test.values(), strict=True))
        for kind, ids in test.items():
            sub = bool(grams & trigrams(lookup(table, ids)))
            action = paired[kind, i, 4, 1, 1]
            correct = bool(
                action["returned"]
                and action["index"] == target
                and action["order"] == flip
            )
            near = counts[kind, i, "near", "map"]
            panel.append(
                dict(
                    group=i,
                    kind=kind,
                    plus=ids[0],
                    minus=ids[1],
                    gold_plus=gold[0],
                    gold_minus=gold[1],
                    shared_ids=same,
                    trigram=int(sub),
                    recovered=int(correct),
                    **near,
                )
            )
            for view, val in (
                ("total", 1),
                ("same", same),
                ("trigram", int(sub)),
                ("exact", int(correct)),
            ):
                for method, arm in (
                    ("near", "map"),
                    ("shifted", "map"),
                    ("split", "map"),
                    ("near", "split"),
                    ("blind", "map"),
                    ("oracle", "map"),
                    ("literal", "map"),
                ):
                    ix = (kind, view, val, method, arm)
                    summaries[ix].update(counts[kind, i, method, arm])
                    summaries[ix]["groups"] += 1
                used[kind, view, val].update(ids)
    data = [
        dict(
            kind=k,
            view=view,
            value=val,
            method=m,
            arm=arm,
            unique_near_keys=len(used[k, view, val]),
            **acc,
        )
        for (k, view, val, m, arm), acc in sorted(summaries.items())
    ]
    return panel, data


def audit(out, tokenizer=None):
    out.mkdir(exist_ok=True, parents=True)
    inv, paired, counts = parse()
    cases = examples(paired)
    table = surfaces(out, cases, inv, paired, tokenizer)
    panel, data = summarize(table, inv, paired, counts)
    save(out / "conditions.csv", panel)
    save(out / "breakdown.csv", data)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--tokenizer", type=Path)
    args = cli.parse_args()
    audit(args.out, args.tokenizer)
