"""Exploratory re-reading of stored 07c rows before LRC-09. No model is run and nothing here confirms LRC-09.

In 07c every list showed two keys and asked other real words. Exchanging the two answers moves the log odds
of each asked word toward one key. The signed half-difference is the word's side.
All comparisons are between different layouts with the opposite assignment of rows to the two keys.

usage: python lookback09.py weights.safetensors tokenizer.json
"""

import collections
import csv
import gzip
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE), str(ROOT / "lrc07/words")]
import plan_words as words  # noqa: E402
from judge09 import controls, drawn  # noqa: E402
from space09 import DIRECTIONS, Space, embedding, unit  # noqa: E402
from stock09 import stock, text  # noqa: E402

FRAMES = range(4, 8)
TWO = list(itertools.combinations(range(4), 2))
CROSS = [
    (a, o, b, 1 - o) for a, b in itertools.permutations(range(4), 2) for o in (0, 1)
]


def table(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as fp:
        yield from csv.DictReader(fp)


def sides():
    """Per list group: keys, asked words and side[word, frame, order]."""
    plan = json.loads((ROOT / "lrc07/words/inventory.json").read_text())
    base = ROOT / "lrc07/projection"
    asked = {}
    for r in table(base / "prepared/queries.csv"):
        asked[r["group"], r["kind"], r["j"]] = int(r["first"]), int(r["second"])
    odds = collections.defaultdict(dict)
    for kind in ("projection", "neighbor"):
        for r in table(base / f"data/{kind}.csv.gz"):
            if r["arm"] == "map":
                cell = int(r["frame"]), int(r["m"]), int(r["o"])
                for word, value in zip(
                    asked[r["group"], kind, r["j"]], (r["pos"], r["neg"])
                ):
                    odds[int(r["group"]), word][cell] = float(value)
    out = []
    for i in sorted({g for g, _ in odds}):
        d = words.design(plan, i)
        # Words that 07c chose for the shown pair were selected to be close to its keys.
        chosen = {
            w
            for (g, _, j), pair in asked.items()
            if (int(g), int(j)) == (i, d["target"])
            for w in pair
        }
        ask = sorted(w for g, w in odds if g == i and w not in chosen)
        x = np.array(
            [
                [
                    [[odds[i, w][f, s * o, o] for s in (1, -1)] for o in (1, -1)]
                    for f in FRAMES
                ]
                for w in ask
            ]
        )
        out.append(
            dict(
                keys=d["keys"][2 * d["target"] : 2 * d["target"] + 2],
                ask=ask,
                side=d["flip"] * (x[..., 0] - x[..., 1]) / 2,
            )
        )
    return out


def alone(space, tokenizer):
    """What single inputs of this shape brought out earlier: how many words may be left, and how a token goes with
    the input table. The invented outputs of power09.py copy the second part."""
    names, shape = text(tokenizer), set(stock(tokenizer)["every"])
    top, js = {}, {}
    for name in ("confirm/attempt-2/confirm_solo.csv", "explore_v08/explore_solo.csv"):
        for r in table(ROOT / "lrc00b/data" / name):
            if r["precision"] == "64":
                a, b = int(r["a"]), int(r["b"])
                top[a], top[b] = int(r["top_a"]), int(r["top_b"])
                js[a, b] = float(r["js_ab"])
    ids = np.array(sorted(shape & set(top)))
    of = np.array([top[i] for i in ids])
    said = [names.get(t, "") for t in of]
    letters = np.array([re.fullmatch("Ġ?[A-Za-z]+", t) is not None for t in said])
    print("  LRC-00-B: words", len(ids), "top token of letters only", letters.sum())
    print(
        "    the input word goes on in",
        sum(t[0] != "Ġ" for t, k in zip(said, letters) if k),
        'and " of" follows in',
        sum(t == "Ġof" for t in said),
    )
    for name, keep in (("letters only", letters), ("all tokens", letters | True)):
        w, t = ids[keep], of[keep]
        *near, few = space.closeness(w)
        out = []
        for a, b in itertools.combinations(range(len(w)), 2):
            c = controls(near, t, t == t, a, b) if t[a] == t[b] else ([], [])
            if min(map(len, c)):
                other = [few[k, v].mean() for k, v in zip((a, b), c)]
                out.append(few[a, b] - np.mean(other))
        print(
            "    same token minus controls alike in the other two, cosine in 8 directions,"
            f" {name}: {np.mean(out):+.3f} ({len(out)} pairs)"
        )
    # The words whose token is letters only. A token begins a new word (a leading space) or goes on with the input word.
    w, t = ids[letters], of[letters]
    begins = np.array([names[k][0] == "Ġ" for k in t])
    count = np.array(sorted(collections.Counter(t.tolist()).values()))
    first = space.strong(w, 1)[:, 0]
    higher = (first[begins][:, None] > first[~begins]).mean()
    near = space.closeness(w)
    alike = []
    for a, b in itertools.combinations(range(len(w)), 2):
        c = controls(near[:2], t, begins | True, a, b) if t[a] == t[b] else ([], [])
        if min(map(len, c)):
            alike.append(np.mean([(begins[v] == begins[a]).mean() for v in c]))
    print(
        "    letters only: %d different tokens, the largest %.0f%% of the words, two words share one with chance %.1f%%"
        % (
            len(count),
            100 * count[-1] / len(w),
            100 * (count * (count - 1)).sum() / len(w) / (len(w) - 1),
        )
    )
    print(
        "    the token begins a new word: %d of %d; chance %.2f that such a word lies higher in direction 1"
        % (begins.sum(), len(w), max(higher, 1 - higher))
    )
    print(
        "    controls alike in the two wider cosines only: %.0f%% have a token of the kind of the pair (%d pairs)"
        % (100 * np.mean(alike), len(alike))
    )
    # JS is stored only for the pairs of LRC-00-B, most of them of other shapes.
    said = {k: names.get(t, "") for k, t in top.items()}
    pairs = [p for p in js if all(re.fullmatch("Ġ?[A-Za-z]+", said[k]) for k in p)]
    a, b = np.array(pairs).T

    def z(v):
        return (v - v.mean()) / v.std()

    few = (unit(space.strong(a, 8)) * unit(space.strong(b, 8))).sum(1)
    full = (space.words[a] * space.words[b]).sum(1)
    same = np.array([top[p] == top[q] for p, q in pairs])
    alike = np.array([(said[p][0] == "Ġ") == (said[q][0] == "Ġ") for p, q in pairs])
    y = np.log([js[p] for p in pairs])
    x = np.c_[np.ones(len(a)), z(full), z(few), same, alike]
    c = least(x, y)
    print(
        "    pairs of any shape with letters only, median JS: same token %.3f (%d pairs), other token %.3f (%d pairs)"
        % (
            np.exp(np.median(y[same])),
            same.sum(),
            np.exp(np.median(y[~same])),
            (~same).sum(),
        )
    )
    print(
        "    log JS = %.3f %+.3f z(cosine) %+.3f z(cosine in 8) %+.3f (same token) %+.3f (same kind), rest sd %.3f"
        % (*c, (y - x @ c).std())
    )
    with_start = {"solo": {}, "bos": {}}
    for r in table(ROOT / "lrc00/data/double.csv"):
        for w, k in ((r["a"], r["top_a"]), (r["b"], r["top_b"])):
            if int(w) in shape and r["condition"] in with_start:
                with_start[r["condition"]][int(w)] = int(k)
    solo, bos = with_start.values()
    both = solo.keys() & bos.keys()
    kept = sum(solo[w] == bos[w] for w in both)
    print("  LRC-00: words", len(both), "same top token with a start token", kept)


def interval(value, groups, rng, draws=2000):
    """Resample list groups."""
    boot = [
        value([groups[k] for k in rng.integers(0, len(groups), len(groups))])
        for _ in range(draws)
    ]
    return value(groups), *np.quantile(boot, [0.025, 0.975])


def ratio(groups):
    a = np.sum(groups, 0)
    return a[0] / a[1] if a[1] else np.nan


def centre(v):
    return v - v.mean(0)


def signs(y):
    return np.sign(y - np.median(y, 0))


def agreement(s):
    """Same side in percent, for all pairs of words. The diagonal compares each word with itself."""
    return 50 + 50 * np.mean(
        [np.outer(s[:, a, o], s[:, b, p]) for a, o, b, p in CROSS], 0
    )


def least(x, y):
    return np.linalg.lstsq(x, y, rcond=None)[0]


def main(weights, tokenizer):
    rng, extra_rng = (np.random.default_rng(209000000 + k) for k in (0, 2))
    space, lists = Space(weights), sides()
    n = len(lists)
    print("list groups", n, "asked words", sum(len(x["ask"]) for x in lists), end=" ")
    print("distinct", len({w for x in lists for w in x["ask"]}))
    for x in lists:
        x["pair"] = np.triu_indices(len(x["ask"]), 1)
        x["agree"] = agreement(signs(x["side"]))
        x["near"] = space.closeness(x["ask"])
        x["mean"] = centre(x["side"].mean((1, 2)))
        x["close"] = np.stack([space.to_keys(x["ask"], [k])[0] for k in x["keys"]], 1)
        x["cue"] = centre(x["close"][:, 0] - x["close"][:, 1])
        x["squares"] = centre(x["close"][:, 0] ** 2 - x["close"][:, 1] ** 2)

    print("\nTwo different words: same side (%), by input cosine")
    for lo, hi in ((-1, 0), (0, 0.05), (0.05, 0.1), (0.1, 0.15), (0.15, 0.2), (0.2, 1)):
        part = []
        for x in lists:
            c = x["near"][0][x["pair"]]
            keep = (c >= lo) & (c < hi)
            part.append((x["agree"][x["pair"]][keep].sum(), keep.sum()))
        print(
            "  %5.2f to %.2f  pairs %5d  %.1f [%.1f, %.1f]"
            % (lo, hi, sum(p[1] for p in part), *interval(ratio, part, rng))
        )
    own = [(np.trace(x["agree"]), len(x["ask"])) for x in lists]
    print("One word against itself: %.1f [%.1f, %.1f]" % interval(ratio, own, rng))

    print("\nHow much of the repeating side is closeness to the two keys")
    fold = rng.permutation(n) % 8

    def share(groups):
        c = least(
            np.concatenate([g["cue"] for g in groups]),
            np.concatenate([g["mean"] for g in groups]),
        )
        got = np.concatenate([g["cue"] @ c for g in groups])
        return 100 * (got**2).mean() / repeating(groups)

    def repeating(groups):
        d = [centre(g["side"]).mean(2) for g in groups]
        return np.concatenate(
            [np.mean([v[:, a] * v[:, b] for a, b in TWO], 0) for v in d]
        ).mean()

    print("  share %.0f%% [%.0f, %.0f]" % interval(share, lists, rng))

    # Two more ways to be alike: rank of the token ID, which follows frequency, and length of the embedding.
    size = np.linalg.norm(embedding(weights), axis=1)
    seen = np.array(sorted({w for x in lists for w in x["ask"] + x["keys"]}))
    for x in lists:
        for name, of in (("rank of the ID", seen * 1.0), ("length", size[seen])):
            place = dict(zip(seen, np.argsort(np.argsort(of)) / len(seen) - 0.5))
            one, two = (place[k] for k in x["keys"])
            x[name] = centre(np.array([place[w] for w in x["ask"]]) * (one - two))

    def beside(groups, name):
        a = np.concatenate([np.c_[g["cue"], g[name]] for g in groups])
        c = least(a, np.concatenate([g["mean"] for g in groups]))[-1]
        return 100 * c * abs(c) * (a[:, -1] ** 2).mean() / repeating(groups)

    for name in ("rank of the ID", "length"):
        own_rng = np.random.default_rng(209000001)
        e = interval(lambda g, name=name: beside(g, name), lists, own_rng)
        print(
            "  a match in %s, beside the two cosines: %+.1f%% [%.1f, %.1f]" % (name, *e)
        )

    # How unevenly keys pull. If the pulls of the two keys differ, words close to both keys go together too.
    def uneven(groups):
        c = least(*(np.concatenate([g[k] for g in groups]) for k in ("cue", "mean")))
        x, z = [], []
        for g in groups:
            i, j = g["pair"]
            one, both = g["cue"] @ c, centre(g["close"].sum(1)) @ c
            v = centre(g["side"])
            z.append(
                np.mean([np.outer(v[:, a, o], v[:, b, p]) for a, o, b, p in CROSS], 0)
            )
            z[-1] = (z[-1] + z[-1].T)[i, j] / 2
            mixed = np.outer(one, both)
            terms = np.outer(one, one), np.outer(both, both), mixed + mixed.T
            x.append(np.stack([np.ones((len(v), len(v))), *terms], -1)[i, j])
        return np.sqrt(2 * max(least(np.concatenate(x), np.concatenate(z))[2], 0))

    e = interval(uneven, lists, extra_rng, 500)
    print("  spread of how strongly keys pull: %.2f [%.2f, %.2f]" % e)

    # A line learned on other lists.
    def learned(columns):
        out = []
        for f, x in zip(fold, lists):
            others = [g for h, g in zip(fold, lists) if h != f]
            a = np.concatenate([columns(g) for g in others])
            out.append(
                columns(x) @ least(a, np.concatenate([g["mean"] for g in others]))
            )
        return out

    taken = {
        "as measured": [np.zeros(len(x["ask"])) for x in lists],
        "a line": learned(lambda g: g["cue"]),
    }
    bent = learned(lambda g: np.c_[g["cue"], g["squares"]])
    y = np.concatenate([x["mean"] for x in lists])
    for name, parts in (("a line", taken["a line"]), ("with squares", bent)):
        rest = y - np.concatenate(parts)
        left = (y @ y - rest @ rest) / len(y) / repeating(lists)
        print("  learned on other lists, %s: %.0f%%" % (name, 100 * left))

    print(
        "\nThe key a word goes with, as measured and against the other words of its list"
    )
    first = [np.sign(x["side"]) for x in lists]
    for name, parts in (("the middle word", None), ("a line and the middle word", 1)):
        other = [
            signs(x["side"] - (part[:, None, None] if parts else 0))
            for x, part in zip(lists, taken["a line"])
        ]
        changed = np.concatenate([(a != b).ravel() for a, b in zip(first, other)])
        print("  changed by taking out %s: %.0f%%" % (name, 100 * changed.mean()))
    one = np.concatenate([(50 + 50 * abs(s.mean(0))).ravel() for s in first])
    print(
        "  words that go with the same key in a list: median %.0f%%, over 80%% in %.0f%% of the lists"
        % (np.median(one), 100 * (one > 80).mean())
    )

    print("\nOther asked words vote on a word's side, weighted by input closeness")
    for how, parts in taken.items():
        rows = []
        for x, part in zip(lists, parts):
            s = signs(x["side"] - part[:, None, None])
            row = [np.trace(agreement(s))]
            for m in x["near"][:2]:
                w = drawn(m)
                row.append(
                    sum(
                        (50 + 50 * np.sign(w @ s[:, b, p]) * s[:, a, o]).sum()
                        for a, o, b, p in CROSS
                    )
                    / len(CROSS)
                )
            rows.append((*row, len(s)))
        for c, name in enumerate(
            ("itself", "table cosine", f"cosine in {DIRECTIONS} directions")
        ):
            print(
                "  %s, told by %s: %.1f [%.1f, %.1f]"
                % (
                    how if how == "as measured" else how + " taken out",
                    name,
                    *interval(ratio, [(r[c], r[3]) for r in rows], rng),
                )
            )

    print("\nOne map fitted on other lists, tested on lists whose keys it never saw")
    group = np.concatenate([np.full(len(x["ask"]), k) for k, x in enumerate(lists)])
    y = np.concatenate([x["mean"] for x in lists])
    base = np.concatenate([x["cue"] for x in lists])
    for d in (8, 16, 30):
        x = np.concatenate(
            [
                centre(
                    (
                        space.strong(g["ask"], d)[:, :, None]
                        * -np.diff(space.strong(g["keys"], d), axis=0)
                    ).reshape(len(g["ask"]), -1)
                )
                for g in lists
            ]
        )
        x /= np.sqrt((x**2).mean())
        extra = np.zeros(len(y))
        for f in range(8):
            te = fold[group] == f
            tr = ~te
            gram = x[tr] @ x[tr].T + 3 * x.shape[1] * np.eye(tr.sum())
            left = y[tr] - base[tr] @ least(base[tr], y[tr])
            extra[te] = x[te] @ x[tr].T @ np.linalg.solve(gram, left)

        def partial(chosen):
            k = np.concatenate([np.flatnonzero(group == g) for g in chosen])
            clean = [v[k] - base[k] @ least(base[k], v[k]) for v in (extra, y)]
            return np.corrcoef(*clean)[0, 1]

        e = interval(partial, list(range(n)), rng, 300)
        print("  %2d directions: partial r %.3f [%.3f, %.3f]" % (d, *e))

    print("\nWords whose single-input top token is stored (LRC-00-B, FP64)")
    top = {}
    for name in ("confirm/attempt-2/confirm_solo.csv", "explore_v08/explore_solo.csv"):
        for r in table(ROOT / "lrc00b/data" / name):
            if r["precision"] == "64":
                top[int(r["a"])], top[int(r["b"])] = r["top_a"], r["top_b"]
    part = []
    for x in lists:
        a, b = x["pair"]
        w = x["ask"]
        keep = np.array([w[i] in top and w[j] in top for i, j in zip(a, b)])
        a, b = a[keep], b[keep]
        same = np.array([top[w[i]] == top[w[j]] for i, j in zip(a, b)], float)
        part.append(
            np.c_[
                x["agree"][a, b],
                same,
                same * 0 + 1,
                x["near"][0][a, b],
                x["near"][1][a, b],
            ]
        )
    count = np.concatenate(part)[:, 1]
    for name, cols in (("free", [1, 2]), ("held", [1, 2, 3, 4])):

        def gap(chosen, cols=cols):
            z = np.concatenate(chosen)
            return least(z[:, cols], z[:, 0])[0]

        print(
            "  same token minus other token, input closeness %s: %+.1f points [%.1f, %.1f]"
            % (name, *interval(gap, part, rng)),
            "(%d and %d pairs)" % (count.sum(), (1 - count).sum()),
        )

    print("\nSingle inputs of the shape used in LRC-09")
    alone(space, tokenizer)

    print("\nSizes for the invented worlds (nat^2)")
    word = repeating(lists)
    total = np.concatenate([centre(x["side"]).ravel() for x in lists]).var()
    lean = np.array([x["side"].mean(0) for x in lists])
    steady = np.mean([lean[:, a].mean(1) * lean[:, b].mean(1) for a, b in TWO])
    print(
        "  side of a word, repeating %.3f, in one list only %.3f" % (word, total - word)
    )
    print(
        "  lean of a list, repeating %.3f, in one list only %.3f"
        % (steady, (lean**2).mean() - steady)
    )
    size_rng = np.random.default_rng(209000004)
    each = np.mean([lean[:, a].mean(1) * lean[:, b].mean(1) for a, b in TWO], 0)
    e = interval(np.mean, list(each), size_rng)
    print("    the lean that repeats: %.3f [%.3f, %.3f]" % e)
    # Uneven following: where the leans of two lists agree more, the words spread alike more.
    x, c = [], least(base, y)
    for k, g in enumerate(lists):
        v = centre(g["side"]) - (g["cue"] @ c)[:, None, None]
        x.append(
            [
                (
                    lean[k, a, o] * lean[k, b, p],
                    (v[:, a, o] * v[:, b, p]).sum() / (len(v) - 1),
                )
                for a, o, b, p in CROSS
            ]
        )

    def following(groups):
        return np.sqrt(max(np.polyfit(*np.concatenate(groups).T, 1)[0], 0))

    e = interval(following, x, size_rng)
    print("  spread of how strongly words follow the lean %.2f [%.2f, %.2f]" % e)

    def heavier(groups):
        a, b = (np.concatenate([g[k] for g in groups]) for k in ("cue", "mean"))
        one, two = least(a, b) * a.std(0)
        return two / one if one > 0 else np.inf

    e = interval(heavier, lists, size_rng)
    print(
        "  weight of the cosine in 30 directions, the full one being 1: %.1f [%.1f, %.1f]"
        % e
    )
    # Size of the changes left in a list group. Two halves of its words share what belongs to the group.
    half_rng, halves = np.random.default_rng(209000003), []
    left = [g["side"] - (g["cue"] @ c)[:, None, None] for g in lists]
    left = [np.abs(v - np.median(v, 0)) for v in left]
    for _ in range(200):
        parts = [np.array_split(half_rng.permutation(v), 2) for v in left]
        halves.append(np.log([[np.median(h) for h in p] for p in parts]))

    def sizes(groups):
        v = np.array(groups)
        v = v - v.mean(0)
        both = (v[..., 0] * v[..., 1]).sum(0).mean() / (len(v) - 1)
        return np.sqrt(np.exp(max(both, 0)) - 1)

    e = interval(sizes, list(np.stack(halves, 1)), size_rng)
    print(
        "  spread of the size of all changes over the list groups %.2f [%.2f, %.2f]" % e
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
