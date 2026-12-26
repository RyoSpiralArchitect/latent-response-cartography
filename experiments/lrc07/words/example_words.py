"""First-in-order illustrations, derived after testing. No selection feeds back into the study."""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_words as w
import select_words as sel
from plan_words import p, require


def typed(folder, stem):
    with (folder / (stem + ".csv")).open(encoding="ascii", newline="") as fp:
        yield from csv.DictReader(fp)


def cases(root):
    cal = root / "calibrate"
    test = root / "apply"
    obj = w.manifest()
    chosen = {
        int(row["group"]): row
        for row in typed(cal, "selected")
        if row["method"] == "near"
    }
    results = {}
    tests = {}
    for row in sel.reading(test, "test", sel.TEST):
        i, style, f, arm, m, o, j, lp, ln, tp, tn = row
        if arm == "map" and int(j) == int(chosen[int(i)]["index"]):
            tests[int(i), int(f), int(m), int(o)] = (
                tuple(map(float, (lp, ln))),
                tuple(map(int, (tp, tn))),
            )
    require(len(tests) == 1536, "example keys")
    for row in typed(test, "reading"):
        if row["method"] != "near" or row["arm"] != "map":
            continue
        i, f, m, o = [int(row[k]) for k in ("group", "frame", "m", "o")]
        style = row["style"]
        categories = ["first"]
        if row["returned"] == "0":
            categories.append("fallback")
        elif row["exact"] == "0":
            categories.append("miss")
        elif row["top_both"] == "1":
            categories.append("both_top")
        elif row["both"] == "1":
            categories.append("both_binary")
        else:
            categories.append("read_only")
        if all(key in results for key in categories):
            continue
        plan = w.design(obj, i)
        choice = chosen[i]
        j = int(choice["index"])
        positive = int(int(choice["direction"]) < 0)
        keys = plan["keys"][2 * j : 2 * j + 2]
        stem = w.stem(plan, f, ("map", m, o), style)
        x, y = plan["frames"][f]["names"][:2]
        odds, leaders = tests[i, f, m, o]
        queries = []
        for idx in (positive, 1 - positive):
            ans = [x, y][int((m * o < 0) ^ (idx != positive))]
            queries.append(
                dict(
                    ids=[*stem, keys[idx], *w.STYLES[style]],
                    requested=ans,
                    lo=odds[idx],
                    leader=leaders[idx],
                )
            )
        require(
            sum(z["requested"] == z["leader"] for z in queries) == int(row["top"]),
            "top match",
        )
        require(
            sum((1 if z["requested"] == x else -1) * z["lo"] > 0 for z in queries)
            == int(row["binary"]),
            "binary match",
        )
        for key in categories:
            results.setdefault(
                key,
                dict(
                    group=i,
                    frame=f,
                    m=m,
                    o=o,
                    x=x,
                    y=y,
                    prediction=choice,
                    queries=queries,
                ),
            )
    return results


def display(out, tokenizer=None):
    results = cases(w.HERE / "data")
    table = set()
    for result in results.values():
        for q in result["queries"]:
            table.update((*q["ids"], q["requested"]))
    if tokenizer is not None:
        from tokenizers import Tokenizer

        require(p.base.digest(tokenizer) == p.base.TOKENIZER, "tokenizer")
        tok = Tokenizer.from_file(str(tokenizer))
        words = {str(v): tok.decode([v]) for v in sorted(table)}
        with (out / "surfaces.json").open("xb") as fp:
            fp.write(w.h.d.encode(words))
    else:
        words = json.loads((w.HERE / "examples/surfaces.json").read_bytes())
        require(set(map(int, words)) == table, "surface coverage")
    for result in results.values():
        for q in result["queries"]:
            txt = q["text"] = "".join(words[str(v)] for v in q["ids"])
            require(len(txt.splitlines()) == 13, "twelve examples")
            if tokenizer is not None:
                for k in [None, result["x"], result["y"]]:
                    inp = [] if k is None else [k]
                    seq = txt if k is None else txt + words[str(k)]
                    require(tok.encode(seq).ids == q["ids"] + inp, "round trip")
    with (out / "examples.json").open("xb") as fp:
        fp.write(w.h.d.encode(results))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--tokenizer", type=Path)
    args = cli.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    display(args.out, args.tokenizer)
