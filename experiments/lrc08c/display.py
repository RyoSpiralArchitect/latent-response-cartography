"""Show the double-attention study and the independent full-context reference at each change."""

import argparse
import csv
from itertools import batched
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan_c as c
from plan_c import q, require, WIDTHS
import explore
from readings import lines
from transitions import Pair


def collect(rows, only):
    """Retain the two decisions per side, in 4 aligned pairs of endpoints."""
    result = {}
    for group in batched(rows, 2 * len(WIDTHS)):
        require(len(group) == 2 * len(WIDTHS), "incomplete width check")
        n, path, k = group[0][:3]
        require(n.isdigit() and path in q.PATHS and k.isdigit(), "width key")
        if only and int(n) not in only:
            continue
        all_sites = result.setdefault(n, {}).setdefault(path, {})
        require(k not in all_sites, "duplicate width check")
        item = []
        for width, pair in zip(WIDTHS, batched(group, 2), strict=True):
            for tick, row in zip(c.bounds(int(k), width), pair, strict=True):
                require(
                    row[:5] == [n, path, k, str(width), str(tick)],
                    "unexpected width tick",
                )
                a, b, p, r, j = row[5:]
                item.append(Pair(float(a), float(b), int(p), int(r), float(j)).state())
        all_sites[k] = item
    return result


def precision_data(root, only):
    with lines(root, "widths.csv") as inp:
        rows = csv.reader(inp)
        require(tuple(next(rows)) == c.WIDTH_HEADER, "width columns")
        checks = collect(rows, only)
    with lines(root, "close.csv") as inp:
        rows = csv.reader(inp)
        require(tuple(next(rows)) == q.CLOSE, "replay columns")
        expected = set()
        for pair in batched(rows, 2):
            u, v = pair
            require(u[:3] == v[:3] and [u[3], v[3]] == ["0", "1"], "side order")
            if not only or int(u[0]) in only:
                key = tuple(u[:3])
                require(key not in expected, "duplicate bracket")
                expected.add(key)
    require(
        expected
        == {
            (n, p, k)
            for n, trial in checks.items()
            for p, sites in trial.items()
            for k in sites
        },
        "width coverage",
    )
    for n, entry in checks.items():
        yield f'<script type="application/json" id="w{int(n)}">{explore.safe_json(entry)}</script>\n'


def template():
    html = (c.BASE / "viewer.html").read_text().replace("LRC-08B", "LRC-08C")
    hooks = [
        ("PYTHIA-70M</p>", "PYTHIA-70M　/　注意 FP64</p>"),
        (
            '<div id="jump" class="compact"></div>',
            '<div id="jump" class="compact"></div>\n    <div id="precision"></div>',
        ),
        (
            "function showWindow(){",
            (c.HERE / "comparison.js").read_text() + "\nfunction showWindow(){",
        ),
        ("  if(!part)return;", "  if(!part)return;\n  drawPrecision(k);"),
        ("</style>", (c.HERE / "comparison.css").read_text() + "\n</style>"),
    ]
    for src, dst in hooks:
        require(html.count(src) == 1, "viewer hook " + src)
        html = html.replace(src, dst)
    return html.split("<!--MEASURED_POINTS-->")


def build(root, dest, tokenizer=None, only=None):
    info = json.loads((root / "run.json").read_bytes())
    require(
        info.get("experiment") == "LRC-08C"
        and info["precision_widths"] == list(WIDTHS)
        and info["attention_softmax"] == "float64"
        and info["reference_softmax"] == "float32",
        "08C inputs",
    )
    before, after = template()
    with dest.open("x", encoding="utf-8", newline="") as fp:
        fp.write(before)
        fp.writelines(explore.payload(root, tokenizer, only))
        fp.writelines(precision_data(root, only))
        fp.write(after)


def render(out):
    import figures

    out.mkdir(parents=True, exist_ok=False)
    figures.crossings(c.DATA, c.DATA, out)
    figures.profiles(c.DATA, c.DATA, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--trials", nargs="+", type=int)
    cli.add_argument("--tokenizer", type=Path)
    cli.add_argument(
        "--figures",
        action="store_true",
        help="Render both static figures into a new directory instead",
    )
    opt = cli.parse_args()
    if opt.figures:
        require(not opt.trials and opt.tokenizer is None, "figures use the full study")
        render(opt.out)
    else:
        build(c.DATA, opt.out, opt.tokenizer, set(opt.trials or []))
    print("Saved", opt.out)
