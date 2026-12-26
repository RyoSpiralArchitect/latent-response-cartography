"""LRC-07a. Lock new lists and map order. Reuse the frozen estimates, never refit."""

import hashlib
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "lrc06"
sys.path.insert(0, str(OLD / "rotation"))
import plan_rot as r
import estimate_rot as est
from plan_rot import h, p, require as require

PARENT = "ca27470d4967926f3f5faa42cf65af26b827eb50"
FROZEN = {
    "L": "bd4926e6807c3b8338670d750bba7d2f97aaaa22fbfaeaafaa67c289dfd7a26b",
    "U": "69d531d965bef11278da43b86a3fcd1b15fac9d3dede06acac0f8cf77fbe83c7",
}
PLAN = "3dcef6ad059dbdd5d3f35eca5379ef7cbce6b482daaad2744f74b8f38145123b"
INPUTS = "8b46d17c1a2e48cc9c262b53367857239ed76bd2593eee9a93daecdbe2e04d82"
SWAP_PLAN = "6937beece46ad52114044d0840b134e7f4584cb570d030e207a4341d8fb4a935"
SWAP_INPUTS = "6d3a1ad7e5d56174f248035344db97d3fa7af044fedeed06fcaa2d60cede7a69"
MARKERS = OLD / "transfer/vocab.json"
N = r.N
SEED = 207070000
OFFSET = 70000
FRAMES = 4
WIDTH = 8
OPERATIONS = ("read", "turn", "split_read", "next", "strongest", "small")
SUFFIXES = ("", "_U")
SLOTS = tuple(name + extra for extra in SUFFIXES for name in OPERATIONS) + ("repeat",)
ARMS = ("map", "split")
STEMS = tuple(itertools.product(ARMS, p.SIGNS, p.SIGNS))
POINTS = tuple(itertools.product(SLOTS, p.SIGNS))
TOTAL = N * FRAMES * len(STEMS)
QUERIES = 1 + len(POINTS)  # center only once
READS = TOTAL * QUERIES
LABELS = ("trial", "plane", "frame", "arm", "m", "o", "polarity", "X", "Y")
OUTPUT = ("trial", "method", "lo_p", "lo_n", "top_p", "top_n", "js")
DUAL = ("trial", "method", "bit", "binary_p", "binary_n")
CONTROL = ("plane", "method", "j", "coefficient")
FILES = ("output.csv", "labels.csv", "actions.csv")
COUNTS = {
    "labels.csv": TOTAL,
    "output.csv": TOTAL * (1 + len(SLOTS)),
    "actions.csv": N * len(SLOTS) * WIDTH,
}
DIRECT = {(0, 0): 0, (0, 3): 1, (N - 1, 0): 2, (N - 1, 3): 3}


def frame(plan, i, f):
    return plan["frames"][i * FRAMES + f]


def build(vocab):
    require(len(vocab) == 1941 and len(vocab) == len(set(vocab)), "word pool")
    names = 3 * N * FRAMES
    obj = dict(inventory=vocab, seed=SEED, frames=[])
    for i, f in itertools.product(range(N), range(FRAMES)):
        start = 3 * (i * FRAMES + f)
        obj["frames"].append(
            p.design(OFFSET + i, f, vocab[names:], vocab[start : start + 3])
        )
    return obj


def marker_set():
    return set(json.loads(MARKERS.read_bytes()))


def change_marker(original, ids):
    require(len(ids) == N * FRAMES and len(set(ids)) == len(ids), "marker count")
    return dict(
        original,
        markers=ids,
        frames=[
            dict(fr, names=[*fr["names"][:2], v])
            for fr, v in zip(original["frames"], ids, strict=True)
        ],
    )


def generate(tokenizer, swap=False):
    base = build(h.pool(tokenizer)[h.NCAND + 2560 :])
    if not swap:
        return base
    pool = set(p.candidates(tokenizer)) - marker_set()
    require(len(pool) == 706, "marker stock")
    return change_marker(base, p.ordered(pool, "07a/marker")[: N * FRAMES])


def trials():
    def sort(j):
        return hashlib.sha256(f"{SEED}/trial/{j}".encode()).digest()

    ids = sorted(range(TOTAL), key=sort)
    return {
        key: num
        for key, num in zip(
            itertools.product(range(N), range(FRAMES), STEMS), ids, strict=True
        )
    }


def prior_ids():
    # Earlier CI stages also validate each plan from scratch. Only the ID sets
    # are needed here. Pin the source bytes and avoid rebuilding older trials.
    used = p.excluded()
    for module in (p, h, r):
        path = module.HERE / "frames.json"
        require(p.base.digest(path) == module.PLAN, "prior inventory")
        previous = json.loads(path.read_bytes())
        if module is p:
            for fr in previous["frames"]:
                used.update(fr["names"] + fr["tokens"])
        else:
            used.update(previous["inventory"])
    return used


def check(plan, swap=False):
    ids = plan["inventory"]
    base = build(ids)
    if swap:
        markers = plan["markers"]
        require(
            set(markers).isdisjoint(set(ids) | marker_set())
            and all(2 <= j <= 50276 for j in markers),
            "marker inventory",
        )
        base = change_marker(base, markers)
    require(
        plan == base
        and all(2 <= j <= 50276 for j in ids)
        and set(ids).isdisjoint(prior_ids()),
        "not new",
    )
    digest = hashlib.sha256()
    index = trials()
    for i, f in itertools.product(range(N), range(FRAMES)):
        fr = frame(plan, i, f)
        stems = [p.templates(fr, "u", *row) for row in STEMS]
        ends = [p.suffix(fr, 1, j) for j in range(QUERIES)]
        require(
            len(set(map(tuple, stems))) == 8 and len(set(map(tuple, ends))) == QUERIES,
            "layouts",
        )
        for stem in stems:
            require(
                len(stem) == 96
                and all(stem.count(v) == 6 for v in fr["names"][:2])
                and all(stem.count(v) == 2 for v in (-5, -6, -7, -8)),
                "exposure",
            )
        digest.update(
            p.serialize([i, f, stems, ends, [index[i, f, key] for key in STEMS]])
        )
    return digest.hexdigest()


def manifest(swap=False):
    file = HERE / ("marked.json" if swap else "frames.json")
    require(p.base.digest(file) == (SWAP_PLAN if swap else PLAN), "file hash")
    plan = json.loads(file.read_bytes())
    require(check(plan, swap) == (SWAP_INPUTS if swap else INPUTS), "trials hash")
    return plan


def read_a():
    result = {}
    for file, cap, extra in (
        (OLD / "rotation/data/estimates.csv", "L", ""),
        (OLD / "transfer/data/paired/estimates.csv", "U", "_U"),
    ):
        require(p.base.digest(file) == FROZEN[cap], "frozen coefficients")
        # No validation-bank responses, targets or evaluation labels.
        for (i, b, arm), col in est.load_weights(file).items():
            if b == "A":
                result[i, arm + extra] = [z[2] for z in col]
    return result


def perpendicular(v):
    # Four fixed right angle rotations, so v dot turn(v) vanishes exactly.
    return [(-v[j + 1] if j % 2 == 0 else v[j - 1]) for j in range(WIDTH)]


def strongest(v):
    j = max(range(WIDTH), key=lambda j: abs(v[j]))
    return [float((v[j] > 0) - (v[j] < 0)) if a == j else 0.0 for a in range(WIDTH)]


def actions(weights, i):
    result = {}
    for extra in SUFFIXES:
        v = weights[i, "map" + extra]
        values = [
            v,
            perpendicular(v),
            weights[i, "split" + extra],
            weights[(i + 1) % N, "map" + extra],
            strongest(v),
            v,
        ]
        result.update({k + extra: w for k, w in zip(OPERATIONS, values, strict=True)})
    return result


def answers(fr, cell):
    arm, m, o = cell
    ids = p.templates(fr, "u", arm, m, o)
    observed = [
        1 if ids[j + 3] == fr["names"][0] else -1
        for j in range(2, 96, 8)
        if ids[j] == -5
    ]
    require(observed == [m * o, m * o * (1 if arm == "map" else -1)], "slot answer")
    return observed[0] * (fr["split_sign"] if arm == "split" else 1)


if __name__ == "__main__":
    swap = "--swap" in sys.argv[3:]
    obj = generate(Path(sys.argv[1]), swap)
    print("trials", TOTAL, "inputs", READS, "templates", check(obj, swap))
    loc = Path(sys.argv[2])
    with loc.open("xb") as fp:
        fp.write(p.serialize(obj))
    print("panel", p.base.digest(loc))
