"""The LRC-09 yardstick and its decisions. The same functions score the invented worlds and the real rows.

half[key pair, context, word]: half the change in the log odds of X over Y when the two keys exchange answers,
positive when the word goes with key 1. Key 1 is the same token in both contexts, whichever is shown first.
close[key pair, word, key, measure]: closeness of the word to key 1 and key 2, as two input cosines (space09).
Words are stored as sets of four in a row: two with the same single-input token, then one control for each.
"""

import numpy as np

SETS = 92  # sets of four words
FEWEST = 46  # with fewer sets no list is measured
OWN = 0.90  # share of the shown keys that have to go with their own answer
# Percent. A word's own side has to tell its side in the other context more often than this.
AGAIN = 55.0
# Percent. A map stays above MAP, where invented worlds without a map do not come. It is not seen below NONE.
MAP, NONE = 54.0, 52.0
# Points. Closeness that the controls do not match may leave nearly EDGE without any link between token and side.
# A shared token is no mark if it cannot pass its controls by MARK.
EDGE, MARK = 0.5, 2.0
# How alike a control and its pair are in the three cosines of space09.
WIDTHS = 0.02, 0.05, 0.10
PAIRS = 40  # pairs of words taken from each end of the map
# Percent. Words without any tie may go together a little more often than half the time.
NEAR = 51.0
Z = 2.5758  # normal quantile for 99%, two-sided: five intervals hold together at 95% or more
MAPS = "agreement in FIND", "expected from the table", "single-input outputs"


def middle(half):
    return np.median(half, axis=2, keepdims=True)


def beside(half, close):
    """Take out, list by list, what goes with closeness to key 1 and to key 2.

    One least-squares fit per list over its words, on the four cosines, their squares and a constant. Every key may
    pull with its own strength, so this cannot be learned in FIND. The squares take out a pull that is not straight.
    """
    x = close.reshape(*close.shape[:2], 4)
    x = np.concatenate([np.ones((*x.shape[:2], 1)), x, x**2], 2)
    gram, goal = np.einsum("kvi,kvj->kij", x, x), np.einsum("kvi,kcv->kic", x, half)
    return half - np.einsum("kvi,kic->kcv", x, np.linalg.solve(gram, goal))


def even(half, close):
    """Bring all key pairs to one size: what is left after closeness and the middle word has a median size of 1.

    Otherwise the few key pairs with the largest changes would settle the numbers that fit() finds for a word.
    """
    left = beside(half, close)
    return half / np.median(np.abs(left - middle(left)), axis=(1, 2), keepdims=True)


def follows(lean, close):
    """What a word may follow in its own way: the lean of a list and the two differences in closeness."""
    near = (close[:, :, 0] - close[:, :, 1])[:, None]
    shape = len(close), 2, close.shape[1]
    columns = lean, near[..., 0], near[..., 1]
    return np.stack([np.broadcast_to(v, shape) for v in columns], -1)


def fit(half, close):
    """Three numbers per word, learned in FIND and used unchanged in CONFIRM: how it follows the lean and closeness.

    They are set so that what is left in one context goes with neither the lean of the OTHER context nor the two
    differences in closeness. A lean has a part that comes back in the other context and a part that does not, and
    words may follow the two unevenly. Least squares within a context would leave some of the first part, which
    looks like a map. The number for the lean is a ratio over what comes back of it. If that is hardly more than
    chance the ratio runs wild and drowns every map, so it is shrunk: s is the mean product of the two leans in
    standard errors, and s = 4 keeps 94%.
    """

    def solve(z, x, y):
        gram, goal = np.einsum("kcvi,kcvj->vij", z, x), np.einsum("kcvi,kcv->vi", z, y)
        return np.linalg.solve(gram, goal[..., None])[..., 0]

    half = even(half, close)
    lean, left = middle(half), beside(half, close)
    x, z = follows(lean, close), follows(lean[:, ::-1], close)
    back = (lean[:, 0] * lean[:, 1]).ravel()
    s = max(back.mean() / back.std() * np.sqrt(len(back)), 0)
    first = solve(z, x, left)[:, :1] * s**2 / (s**2 + 1)
    near = x[..., 1:]
    return np.hstack([first, solve(near, near, left - x[..., 0] * first[:, 0])])


def beyond(half, close, own):
    """The change of a word in size and direction, less what its list and its closeness to the keys already give."""
    half = even(half, close)
    left = beside(half, close)
    left = left - np.einsum("kcvi,vi->kcv", follows(middle(half), close), own)
    return left - middle(left)


def side(half, close, own):
    """+1 or -1: the key a word goes with, seen against the other words of the list."""
    return np.sign(beyond(half, close, own))


def raw(half):
    """The same without taking anything but the middle word away."""
    return np.sign(half - middle(half))


def together(x, a, b):
    """Word a in one context and word b in the other, both ways round: 100, 50 or 0 per key pair."""
    return 50 + 25 * (x[:, 0, a] * x[:, 1, b] + x[:, 1, a] * x[:, 0, b])


def agreement(x):
    """The same for all pairs of words, in percent over the key pairs."""
    m = x[:, 0].T @ x[:, 1] / len(x)
    return 50 + 25 * (m + m.T)


def reader(products, top):
    """The agreement that the input table alone leads one to expect.

    products: one row per pair of words i < j, from space09. The weights are fitted to the agreement given, by least
    squares over the pairs with different single-input tokens, so that a shared token cannot enter the expectation.
    """
    i, j = np.triu_indices(len(top), 1)
    other = top[i] != top[j]
    x = products[other]
    inverse = np.linalg.inv(x.T @ x)

    def expected(agree):
        out = np.zeros((len(top), len(top)))
        out[i, j] = products @ (inverse @ (x.T @ agree[i, j][other]))
        return out + out.T

    return expected


def drawn(closeness):
    """A map as weights: closeness of two words minus what each of them has with the others on average."""
    m = np.array(closeness, float)
    np.fill_diagonal(m, 0)
    mean = m.sum(1) / (len(m) - 1)
    m = m - (mean[:, None] + mean) / 2
    np.fill_diagonal(m, 0)
    return m


def told(weight, x):
    """How often the other words of one context tell a word's side in the other context. One cell per key pair and word.

    Every other word votes with its own side, as strongly as the map places it near to the word in question.
    A word placed far away votes for the other side. An even vote counts as half right.
    """
    first, second = (np.sign(np.round(x[:, c] @ weight, 6)) for c in (1, 0))
    return 50 + 25 * (first * x[:, 0] + second * x[:, 1])


def again(x):
    """How often a word's own side in one context tells its side in the other."""
    return 50 + 50 * x[:, 0] * x[:, 1]


def maps(x, expected, apart):
    """The three maps that may hold for all keys, as weights. The first two use the sides of the key pairs given."""
    seen = agreement(x)
    outputs = -np.log(np.maximum(apart, 1e-9))
    return [drawn(m) for m in (seen, expected(seen), outputs)]


def choose(x, expected, apart):
    """The map that tells best within FIND: drawn on every second key pair, tried on the others, both ways round."""
    rate = np.mean(
        [
            [told(m, x[1 - s :: 2]).mean() for m in maps(x[s::2], expected, apart)]
            for s in (0, 1)
        ],
        0,
    )
    return int(np.argmax(rate)), rate


def learned(find, words, keys):
    """How much nearer each word is to key 1 than to key 2 in CONFIRM, in a measure of closeness learned in FIND.

    find: beyond() of FIND. words: places in the strongest directions. keys: the same for the two keys of every pair,
    for both stages. The changes of FIND are fitted by least squares on all products of a place of the word and a
    difference between the keys. Rows: key pairs of CONFIRM. Columns: words. The middle word is at 0.
    """
    words = words - words.mean(0)
    first, second = (k[:, 0] - k[:, 1] for k in keys)
    form = np.linalg.pinv(first) @ find.mean(1) @ np.linalg.pinv(words).T
    nearer = second @ form @ words.T
    return nearer - np.median(nearer, axis=1, keepdims=True)


def keyed(nearer, confirm):
    """How often the nearer key in this measure tells a word's side. No other word is asked. Cells as in told()."""
    return 50 + 50 * np.sign(nearer) * np.sign(confirm).mean(1)


def without(nearer, confirm):
    """The sides of CONFIRM once this closeness is taken out as well, by one straight line per list."""
    x = (nearer - nearer.mean(1, keepdims=True))[:, None]
    left = confirm - x * (x * confirm).sum(2, keepdims=True) / (x**2).sum(
        2, keepdims=True
    )
    return np.sign(left - middle(left))


def share(by_map, itself):
    """At least this much, in percent, of what repeats in a side comes from one map. One cell per key pair and word.

    Both rates become correlations, as for normal variables: r = sin(pi (rate - 1/2)). The squared correlation with
    the map over the correlation of a word with itself cannot exceed the map's part of what repeats. A coarse or
    noisy map lowers it. The cells average to the estimate and carry its first-order error.
    """
    t, o = np.pi * (by_map / 100 - 0.5), np.pi * (itself / 100 - 0.5)
    m, w = np.sin(t.mean()), np.sin(o.mean())
    value = m * abs(m) / w
    slope_t = 2 * abs(m) * np.cos(t.mean()) / w
    slope_o = -value * np.cos(o.mean()) / w
    return 100 * (value + slope_t * (t - t.mean()) + slope_o * (o - o.mean()))


def controls(space, top, begins, a, b):
    """For each word of the pair: the words as close to it as its partner, with another single-input token.

    begins: whether the single-input token begins a new word (a leading space) or goes on with the input word. Two
    words with one token are always alike in this, so their controls have to be alike in it too.
    """
    out = []
    for p, q in ((a, b), (b, a)):
        ok = np.logical_and.reduce(
            [abs(m[p] - m[p, q]) <= w for m, w in zip(space, WIDTHS)]
        )
        ok &= (top != top[p]) & (begins == begins[p])
        ok[[p, q]] = False
        out.append(np.flatnonzero(ok))
    return out


def gap(x, space, top, begins, usual):
    """Same-token pairs minus their controls, both beyond the agreement usual for words with such embeddings.

    usual: what reader() expects from the agreement in FIND. Rows: sets. Columns: key pairs.
    """
    out = []
    for a in range(0, len(top), 4):
        c = controls(space, top, begins, a, a + 1)
        other = [
            together(x, [w], v).mean(1) - usual[w, v].mean()
            for w, v in zip((a, a + 1), c)
        ]
        pair = together(x, a, a + 1) - usual[a, a + 1]
        out.append(pair - (other[0] + other[1]) / 2)
    return np.array(out)


def extremes(weight, allowed, nearest):
    """The nearest or the farthest pairs on the map among those allowed. Every word is used once.

    Equal values go to the pair whose words stand earlier in the sets.
    """
    i, j = np.triu_indices(len(weight), 1)
    i, j = (k[allowed[i, j]] for k in (i, j))
    value = np.round(weight[i, j], 9)
    taken, out = set(), []
    for k in np.lexsort((j, i, -value if nearest else value)):
        a, b = int(i[k]), int(j[k])
        if len(out) < PAIRS and not taken & {a, b}:
            taken |= {a, b}
            out.append((a, b))
    return out


def ends(weight, top, apart):
    """Near on the map although the single inputs bring out something else, and far although they bring out one token.

    Something else: another token, and outputs at least as far apart as in the middle pair with different tokens.
    Two outputs may differ in the first token and be nearly the same otherwise. Chosen in FIND.
    """
    same = top[:, None] == top
    i, j = np.triu_indices(len(top), 1)
    other = np.median(apart[i, j][~same[i, j]])
    return (
        extremes(weight, ~same & (apart >= other), True),
        extremes(weight, same, False),
    )


def held(x, pairs):
    """How often the two words of a pair go together. Rows: pairs. Columns: key pairs."""
    return np.array([together(x, a, b) for a, b in pairs])


def by_set(cells):
    """Average the four words of a set. Rows: sets. Columns: key pairs."""
    return cells.reshape(len(cells), -1, 4).mean(2).T


def interval(table, z=Z):
    """Mean and its interval when both the rows and the columns are samples."""
    n, k = table.shape
    e = table - table.mean()
    rows = (e.sum(1) ** 2).sum() * n / (n - 1)
    cols = (e.sum(0) ** 2).sum() * k / (k - 1)
    reach = z * np.sqrt(max(rows + cols - (e**2).sum(), rows, cols)) / (n * k)
    return table.mean(), table.mean() - reach, table.mean() + reach


def gate(half, keys, x):
    """In each stage: do the shown keys go with their own answers, and does a word's side repeat?

    keys[key pair, context, 2]: the same half change when the question is key 1 or key 2 itself.
    """
    own = (keys - middle(half)) * [1, -1] > 0
    itself = interval(by_set(again(x)))
    return {
        "keys on their own side": int(own.sum()),
        "keys asked": own.size,
        "told by itself": itself,
        "go on": bool(own.mean() >= OWN and itself[1] > AGAIN),
    }


def read(found, works=True):
    """The verdicts. Every interval has exactly one reading.

    found: (mean, low, high) for "map", "word", "near" and "far". works: the gate holds in CONFIRM too.
    The two ends of a map say something only if the map itself stays.
    """
    if not works:
        return dict.fromkeys(("map", "word", "near", "far"), "undecided")
    _, low, high = found["map"]
    out = {"map": "stays" if low > MAP else "not seen" if high < NONE else "undecided"}
    _, low, high = found["word"]
    if low > EDGE:
        out["word"] = "mark"
    elif high < -EDGE:
        out["word"] = "apart"
    else:
        out["word"] = "no mark" if high < MARK else "undecided"
    past = {"near": found["near"][1] > NEAR, "far": found["far"][2] < 50}
    for name, yes in past.items():
        held_up = "found" if yes else "not found"
        out[name] = held_up if out["map"] == "stays" else "not read"
    return out
