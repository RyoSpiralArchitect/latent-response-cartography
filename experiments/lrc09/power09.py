"""What the LRC-09 rule says in worlds built by hand. Real input embeddings, invented answers, no model.

Keys and map words are dealt anew from the real words in every repeat. One line per world: T is the rate told by the map
chosen in FIND, S the part of the repeating side that one map holds at least, word the difference between same-token
pairs and their controls, near and far how often the pairs from the two ends of the map go together. By the keys: the
rate told by the nearer key alone, in a measure of closeness learned in FIND, and T once that closeness is taken out as
well. Read as 07c: what the vote of lookback09.py would find here. Means over the repeats, ± the mean half width of the
interval, the standard deviation of the estimate over the repeats, and how often each verdict was given.

usage: python power09.py weights.safetensors tokenizer.json repeats [world ...]
"""

import sys
from collections import Counter

import numpy as np
from judge09 import (
    AGAIN,
    FEWEST,
    MAPS,
    SETS,
    again,
    agreement,
    beyond,
    by_set,
    choose,
    drawn,
    ends,
    fit,
    gap,
    held,
    interval,
    keyed,
    learned,
    maps,
    raw,
    read,
    reader,
    share,
    told,
    without,
)
from pool09 import sets
from space09 import DIRECTIONS, FIRST, Space, unit
from stock09 import deal, stock

KEYS, LETTERS, TOKENS = 192, 1150, 1000
ASKED = 22  # words asked per list group of 07c
# Sizes read from stored 07c rows by lookback09.py, in nat^2.
WORD, REST, LEAN, LEAN_REST = 1.149, 0.668, 0.335, 0.730
NEAR, UNEVEN, PULL, LISTS = 0.41, 0.36, 0.30, 0.17
STRONGER = 4.7  # weight of the cosine in 30 directions beside the full one, both per standard deviation
# The upper ends of the 95% intervals of four of these sizes, all at once.
UPPER = dict(uneven=0.50, pull=0.42, lists=0.21, lasting=0.432)
WORLDS = {
    # No map: nothing holds from one key pair to the next, or only closeness to the two keys does.
    "redrawn": dict(own=1.0),
    "uneven": dict(own=1.0, uneven=0.8, pull=0.6, lists=0.8),
    "unsteady": dict(own=1.0, uneven=0.8, pull=0.6, lists=0.8, lasting=0.0),
    "nearline": dict(near=1.0, pull=0.6),
    "nearer": dict(near=1.0, pull=0.6, bent="sign"),
    "nearest": dict(near=1.0, pull=0.6, bent="square"),
    "nearmost": dict(near=0.8, own=1.0, uneven=0.8, pull=0.6, lists=0.8),
    "leans": dict(own=1.0, leans=2, uneven=0.8),
    "upper": dict(own=1.0, leans=2, **UPPER),
    "leansbig": dict(own=1.0, leans=2, uneven=0.8, lasting=1.0),
    # One map for all keys, coarse to fine.
    "eight": dict(directions=8),
    "one": {},
    "fine": dict(directions=64),
    "finest": dict(directions=256),
    "whole": dict(directions=512),
    "outside": dict(outside=1.0),
    "noisy": dict(noise=2.0),
    "keys": dict(placed=1.0),
    # One map for a part, the rest redrawn for every key pair.
    "quarter": dict(own=0.25),
    "half": dict(own=0.5),
    "most": dict(own=0.7),
    "nearly": dict(own=0.9),
    "keysfew": dict(placed=0.3, own=0.7),
    "keyswide": dict(near=1.0, wide=60),
    "dozen": dict(own=1.0, dozen=12),
    # One map, of which a part follows the single-input outputs.
    "words10": dict(link=0.1),
    "words20": dict(link=0.2),
    "words30": dict(link=0.3),
    "words40": dict(link=0.4),
    "words60": dict(link=0.6),
    "words100": dict(link=1.0),
    # One map, but not a straight one in the table, or one that knows whether the token begins a new word.
    "bent": dict(bell=1.0),
    "kinds": dict(kinds=0.2),
    # Fewer words or sets than hoped for.
    "few": dict(wanted=46),
    "fewredrawn": dict(own=1.0, wanted=46),
    "letters600": dict(letters=600),
    "letters300": dict(letters=300),
}


def spread(rng, amount, *shape):
    """Positive factors with this relative spread. Their mean square over the last axis is 1."""
    x = np.exp(np.sqrt(np.log(1 + amount**2)) * rng.standard_normal(shape))
    return x / np.sqrt((x**2).mean(-1, keepdims=True))


def level(x):
    x = x - x.mean(1, keepdims=True)
    return x / np.sqrt((x**2).mean())


def spots(closeness):
    """Places of the words whose products are these values of closeness: the symmetric root, alike on all machines."""
    values, axes = np.linalg.eigh(closeness)
    return (axes * np.sqrt(np.maximum(values, 0))) @ axes.T


def far_off(x):
    """Squared distances between all words, in units of their median."""
    d = ((x[:, None] - x) ** 2).sum(2)
    return d / np.median(d[np.triu_indices(len(x), 1)])


def alone(rng, space, ids):
    """Invented single-input outputs: a token per word, whether it begins a new word, and JS between words.

    They follow the 78 stored words of LRC-00-B whose token is letters only (lookback09.py): 59% of the tokens go on
    with the input word, and the strongest direction of the table tells these words from the others. One token takes
    every sixth word, half of the 78 have a token of their own, and 4% of all pairs share one. Words with one token are
    closer in the 8 strongest directions than the two wider cosines say, which is why those count 8 times here. The
    logarithm of JS follows the shared token, the kind of token and two cosines as in the stored pairs.
    """
    e = (space.words[ids] - space.center) @ space.axes
    first = e[:, 0]
    first = (first - first.mean()) / first.std() + 0.42 * rng.standard_normal(len(e))
    begins = first > np.quantile(first, 0.59)
    e = np.concatenate([8 * e[:, :8], e[:, 8:]], 1)
    e = e - e.mean(0)
    e = unit(
        np.sqrt(0.95) * e / np.sqrt((e**2).mean())
        + np.sqrt(0.05) * rng.standard_normal(e.shape)
    )
    n, d = e.shape
    tokens = unit(rng.standard_normal((TOKENS, d)))
    size = np.r_[1.15, [0.6] * 4, np.linspace(0.3, 0, TOKENS - 5)]
    vote = np.sqrt(d) * e @ tokens.T + 2.6 * size
    vote[(np.arange(TOKENS) % 2 == 0) != begins[:, None]] = -np.inf
    top = vote.argmax(1)
    few = unit(space.strong(ids, 8))
    log = -0.57 - 0.94 * (top[:, None] == top) - 0.23 * (begins[:, None] == begins)
    for slope, c in (
        (0.083, space.words[ids] @ space.words[ids].T),
        (0.052, few @ few.T),
    ):
        v = c[np.triu_indices(n, 1)]
        log = log - slope * (c - v.mean()) / v.std()
    noise = 0.282 * rng.standard_normal((n, n))
    log = log + (noise + noise.T) / np.sqrt(2)
    apart = np.exp(np.minimum(log, np.log(np.log(2))))
    np.fill_diagonal(apart, 0)
    return top, begins, apart


def world(
    rng,
    space,
    words,
    directions=16,
    own=0.0,
    outside=0.0,
    placed=0.0,
    noise=1.0,
    uneven=UNEVEN,
    dozen=0,
    near=NEAR,
    pull=PULL,
    lists=LISTS,
    bent=None,
    wide=0,
    link=0.0,
    wanted=SETS,
    letters=LETTERS,
    lasting=LEAN,
    leans=1,
    bell=0.0,
    kinds=0.0,
):
    """near: share of the repeating side that closeness to the two keys gives. The other shares are of the rest.

    own: redrawn for each key pair. outside: from a map the input table does not hold. link: from a map in which two
    words are alike when their single-input outputs are. placed: from a map that holds the keys too, and a word goes
    to the nearer key: closeness to the keys in a measure that beside() does not know. bell: from a map in which only
    words near each other in the 8 strongest directions are alike. kinds: goes with whether the single-input token
    begins a new word. What is left: from a map in the strongest directions. There every key pair divides the map
    along a line of its own.
    dozen: that many words always move as one.
    uneven: spread of how strongly words follow the lean that repeats, the lean of one list, and closeness.
    pull: spread of how strongly keys pull. lists: spread of the size of all changes over the key pairs. bent: the
    nearer key takes the word, always as strongly ("sign") or by the square of its own cosine ("square").
    wide: closeness to the keys is nothing but the cosine in that many of the strongest directions.
    lasting: variance of the lean that repeats. leans: it consists of that many, and every word follows each of them
    in a way of its own. letters: words left after the single-input step.
    """
    keys, _, rest = deal(rng.permutation(words))
    ids = np.sort(rest[:letters])
    top, begins, apart = alone(rng, space, ids)
    four, _ = sets(space.closeness(ids), top, begins, apart, wanted)
    pick = four.ravel()
    pool, top, begins = ids[pick], top[pick], begins[pick]
    apart = apart[np.ix_(pick, pick)]
    n = len(pool)
    places = (
        (
            1 - own - outside - link - placed - bell - kinds,
            space.strong(pool, directions),
        ),
        (outside, rng.standard_normal((n, 16))),
        (link, spots(np.exp(-apart / 0.1))),
        (bell, spots(np.exp(-2 * far_off(space.strong(pool, FIRST))))),
        (kinds, np.where(begins, 1.0, -1.0)[:, None]),
    )
    gains = spread(rng, uneven, 2 + leans, n)
    turn = rng.standard_normal((DIRECTIONS, 16)) if placed else None
    group = rng.permutation(n)[:dozen]
    stages = []
    for pair in keys.reshape(2, KEYS, 2):
        close = np.stack([space.to_keys(pool, pair[:, s]) for s in (0, 1)], 2)
        first, second = spread(rng, pull, 2, KEYS)[:, :, None]
        nearer = close[:, :, 0] - close[:, :, 1]
        if bent:
            one, two = (
                np.maximum(close[:, :, s, 1], 0) ** 2 if bent == "square" else 1
                for s in (0, 1)
            )
            toward = np.where(nearer[..., 1] > 0, first * one, -second * two)
        elif wide:
            one, two = (
                unit(space.strong(pair[:, s], wide)) @ unit(space.strong(pool, wide)).T
                for s in (0, 1)
            )
            toward = first * one - second * two
        else:
            both = (
                close[..., 0] / nearer[..., 0].std()
                + STRONGER * close[..., 1] / nearer[..., 1].std()
            )
            toward = first * both[:, :, 0] - second * both[:, :, 1]
        single = rng.standard_normal((KEYS, n))
        if dozen:
            single[:, group] = single[:, group[:1]]
        f = np.sqrt(own) * single
        for part, place in places:
            f = f + np.sqrt(part) * level(
                rng.standard_normal((KEYS, place.shape[1])) @ place.T
            )
        if placed:
            apart_keys = space.strong(pair[:, 0]) - space.strong(pair[:, 1])
            f = f + np.sqrt(placed) * level(
                apart_keys @ turn @ (space.strong(pool) @ turn).T
            )
        f = (
            np.sqrt(WORD * near) * level(toward) * gains[1]
            + np.sqrt(WORD * (1 - near)) * f
        )
        lean = np.sqrt(lasting / leans) * rng.standard_normal((KEYS, leans)) @ gains[2:]
        lean = lean[:, None]
        lean = lean + np.sqrt(LEAN_REST) * rng.standard_normal((KEYS, 2, 1)) * gains[0]
        noises = np.sqrt(REST * noise) * rng.standard_normal((KEYS, 2, n))
        size = spread(rng, lists, KEYS)[:, None, None]
        stages.append((size * (lean + f[:, None] + noises), close))
    return pool, (top, begins, apart), stages, keys.reshape(2, KEYS, 2)


def as_07c(rng, space, pool, stages):
    """The vote that lookback09.py took in the stored rows, taken in this world: ASKED words of a list vote.

    One line on closeness to the two keys is taken out of all lists together, every list is halved at its middle word,
    and the votes are weighted by input closeness. Rates told by the word itself, by the cosine in the table and by
    the cosine in 30 directions. They say which worlds look like the stored rows.
    """
    half, close = (np.concatenate([s[k] for s in stages]) for k in (0, 1))
    nearer, mean = close[:, :, 0] - close[:, :, 1], half.mean(1)
    nearer = nearer - nearer.mean(1, keepdims=True)
    mean = mean - mean.mean(1, keepdims=True)
    line = np.linalg.lstsq(nearer.reshape(-1, 2), mean.ravel(), rcond=None)[0]
    left = half - (nearer @ line)[:, None]
    near, rows = space.closeness(pool)[:2], []
    for x in left:
        pick = rng.choice(len(pool), ASKED, replace=False)
        s = raw(x[None, :, pick])
        votes = [told(drawn(m[np.ix_(pick, pick)]), s).mean() for m in near]
        rows.append([again(s).mean(), *votes])
    return np.mean(rows, 0)


def once(rng, space, words, **kind):
    pool, solo, (find, confirm), keys = world(rng, space, words, **kind)
    top, begins, apart = solo
    expected = reader(space.products(pool), top)
    own = fit(*find)
    before, after = beyond(*find, own), beyond(*confirm, own)
    first, second = np.sign(before), np.sign(after)
    best, _ = choose(first, expected, apart)
    weights = maps(first, expected, apart)
    votes = [told(m, second) for m in weights]
    itself = again(second)
    places = [np.stack([space.strong(k[:, s]) for s in (0, 1)], 1) for k in keys]
    nearer = learned(before, space.strong(pool), places)
    near, far = ends(weights[best], top, apart)
    usual = expected(agreement(first))
    found = {
        "map": interval(by_set(votes[best])),
        "share": interval(by_set(share(votes[best], itself))),
        "word": interval(gap(second, space.closeness(pool), top, begins, usual)),
        "near": interval(held(second, near)),
        "far": interval(held(second, far)),
    }
    pairs = np.arange(0, len(top), 4)
    return dict(
        found=found,
        read=read(found),
        best=best,
        rates=[v.mean() for v in votes],
        itself=itself.mean(),
        keys=keyed(nearer, after).mean(),
        beyond=told(weights[best], without(nearer, after)).mean(),
        old=as_07c(rng, space, pool, (find, confirm)),
        stops=interval(by_set(again(first)))[1] <= AGAIN,
        sets=len(pairs),
        near=len(near),
        far=len(far),
        apart=np.median(apart[pairs, pairs + 1]),
    )


def main(weights, tokenizer, repeats, *names):
    space, words = Space(weights), np.array(stock(tokenizer)["free"])
    for name in names or WORLDS:
        rows = [
            once(np.random.default_rng([209, t]), space, words, **WORLDS[name])
            for t in range(int(repeats))
        ]

        def mean(k):
            return np.mean([r[k] for r in rows], 0)

        def verdict(k):
            x = np.array([r["found"][k] for r in rows])
            tally = Counter(r["read"][k] for r in rows if k in r["read"])
            return (
                f"{x[:, 0].mean():.4f} ±{(x[:, 2] - x[:, 1]).mean() / 2:.4f}"
                f" (sd {x[:, 0].std():.2f})"
            ) + (f" {dict(tally)}" if tally else "")

        rates = ", ".join(f"{m} {v:.1f}" for m, v in zip(MAPS, mean("rates")))
        chosen = Counter(MAPS[r["best"]] for r in rows)
        print(
            f"{name}: T {verdict('map')} | S {verdict('share')} | word {verdict('word')}"
            f" | near {verdict('near')} | far {verdict('far')}"
            f" | told by itself {mean('itself'):.4f}, {rates}"
            f" | by the keys {mean('keys'):.4f}, T without them {mean('beyond'):.4f}"
            f" | read as 07c: itself {mean('old')[0]:.1f}, table cosine {mean('old')[1]:.1f},"
            f" 30 directions {mean('old')[2]:.1f}"
            f" | chosen {dict(chosen)}"
            f" | stops after FIND {sum(r['stops'] for r in rows)}"
            f" | sets {mean('sets'):.1f} (fewest {min(r['sets'] for r in rows)},"
            f" under {FEWEST} in {sum(r['sets'] < FEWEST for r in rows)}),"
            f" near pairs {min(r['near'] for r in rows)}, far pairs {min(r['far'] for r in rows)},"
            f" median JS {mean('apart'):.3f}",
            flush=True,
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
