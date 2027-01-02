"""LRC-09 list design and complete text round trips. No language model."""

import argparse
import hashlib
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STAGES = ("find", "confirm")
N = 192
COLON, NL = 27, 187
ROLE_SHA = "70ec0290787923252f23748897c5411a582123254a0d5df8047a6bedf919e918"
TOK_SHA = "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"
SIZE = dict(keys=768, beside=1536, candidates=4115, answers=1536, decoys=612)
ORDER = list(itertools.permutations(range(4)))


def need(ok, what):
    if not ok:
        raise ValueError(what)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encode(obj):
    return (json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def save(path, obj):
    with Path(path).open("xb") as f:
        f.write(encode(obj))


def read(path):
    return json.loads(Path(path).read_bytes())


def ordered(items, tag):
    return sorted(
        items,
        key=lambda x: hashlib.sha256(f"2026122705/09/{tag}/{x}".encode()).digest(),
    )


def validate(r):
    need({k: len(v) for k, v in r.items()} == SIZE, "inventory sizes")
    need(len(set(sum(r.values(), []))) == sum(SIZE.values()), "role collision")
    need(
        hashlib.sha256(json.dumps(r, sort_keys=True).encode()).hexdigest() == ROLE_SHA,
        "inventory digest",
    )
    return r


def inventory():
    return validate(read(HERE / "roles.json"))


def key_order(order):
    return order.index(0) < order.index(1)


def layout(k):
    """0,1 are keys, 2,3 are the two other repeated words. Two independent orders per half."""
    flip = k // 2 % 4
    a, b = [], []
    for h in (0, 1):
        p = ordered(ORDER, f"rows/{k}/A/{h}")[0]
        reverse = bool(flip & (1 << h))
        choices = [
            q for q in ORDER if q != p and (key_order(q) != key_order(p)) == reverse
        ]
        a.append(p)
        b.append(ordered(choices, f"rows/{k}/B/{h}")[0])
    return a, b


def design(r, k, c):
    """Overall key index 0..383, context 0 or 1. Four decoy slots as in the 07b colon format."""
    stage, local = divmod(k, N)
    i = 2 * k + c
    keys = r["keys"][2 * k : 2 * k + 2]
    other = r["beside"][2 * i : 2 * i + 2]
    answers = r["answers"][2 * i : 2 * i + 2]
    decoys = [
        r["decoys"][306 * stage + (8 * local + 4 * c + j) % 306] for j in range(4)
    ]
    code = ordered(range(4), f"book/{i // 4}")[i % 4]
    first, last = divmod(code, 2)
    book = first, 1 - first, 1 - last, last
    side = ordered([0, 1], f"beside/{i}")[0]
    halves = layout(k)[c]

    def make(swap):
        prefix = []
        for h, order in enumerate(halves):

            def row(word, answer):
                prefix.extend([word, COLON, answers[answer], NL])

            row(decoys[2 * h], book[2 * h])
            for w in order:
                row((keys + other)[w], (w ^ swap) if w < 2 else ((w - 2) ^ side ^ h))
            row(decoys[2 * h + 1], book[2 * h + 1])
        return prefix

    return dict(k=k, c=c, keys=keys, answers=answers, lists=[make(0), make(1)])


def first_is_x(fr):
    pos = fr["lists"][0][::4].index(fr["keys"][0])
    return fr["lists"][0][4 * pos + 2] == fr["answers"][0]


def check_frame(fr):
    a, b = fr["lists"]
    keys, answers = fr["keys"], fr["answers"]
    need(len(a) == len(b) == 48 and a[::4] == b[::4], "common cues")
    need(
        [i for i in range(48) if a[i] != b[i]]
        == [4 * i + 2 for i, x in enumerate(a[::4]) if x in keys],
        "swap",
    )
    for s in (a, b):
        cues = s[::4]
        need(s[1::4] == [COLON] * 12 and s[3::4] == [NL] * 12, "format")
        need(Counter(s[2::4]) == Counter({i: 6 for i in answers}), "answer totals")
        decoys = [cues[i] for i in (0, 5, 6, 11)]
        need(
            len(set(decoys)) == 4 and all(cues.count(w) == 1 for w in decoys), "decoys"
        )
        need(
            len(set(cues[1:5])) == 4
            and set(cues[1:5]) == set(cues[7:11])
            and set(keys) <= set(cues[1:5]),
            "repeats",
        )
        for w in cues[1:5]:
            values = {s[4 * j + 2] for j, v in enumerate(cues) if w == v}
            need(len(values) == (1 if w in keys else 2), "role")
    return fr


def panel(r, stage):
    lo = STAGES.index(stage) * N
    frames = [check_frame(design(r, k, c)) for k in range(lo, lo + N) for c in (0, 1)]
    counts = Counter(
        x for fr in frames for x in fr["lists"][0][::4] if x in set(r["decoys"])
    )
    need(len(counts) == 306 and max(counts.values()) == 6, "decoy use")
    for a, b in zip(frames[::2], frames[1::2], strict=True):
        need(
            set(a["lists"][0]) & set(b["lists"][0]) == {COLON, NL, *a["keys"]},
            "within-pair overlap",
        )
        for h in (0, 1):

            def sign(f):
                v = f["lists"][0][24 * h : 24 * h + 24 : 4]
                return v.index(f["keys"][0]) < v.index(f["keys"][1])

            need(
                (sign(a) != sign(b)) == bool((a["k"] // 2) & (1 << h)), "order balance"
            )
    return frames


def schedule(r):
    out = {}
    for s in STAGES:
        rows = panel(r, s)
        out[s] = hashlib.sha256(encode(rows)).hexdigest()
    return out


def _start(path, candidates):
    from tokenizers import Tokenizer

    global tok, pool
    tok = Tokenizer.from_file(str(path))
    pool = candidates


def _check(fr):
    n = 0
    digest = hashlib.sha256()
    for before in fr["lists"]:
        ids = [before + [v, COLON] for v in pool + fr["keys"]]
        for j in range(0, len(ids), 128):
            batch = ids[j : j + 128]
            texts = tok.decode_batch(batch, skip_special_tokens=False)
            back = tok.encode_batch(texts, add_special_tokens=False)
            for original, returned in zip(batch, back, strict=True):
                need(
                    original == returned.ids,
                    ("round trip", fr["k"], fr["c"], original[-2]),
                )
                n += 1
                digest.update(b"".join(i.to_bytes(2, "little") for i in original))
    return n, digest.digest()


def prepare(path, out):
    import multiprocessing as mp

    sys.path.insert(0, str(HERE))
    import stock09

    need(digest(path) == TOK_SHA, "tokenizer")
    out.mkdir()
    r = validate(stock09.roles(path))
    save(out / "roles.json", r)
    panels = [panel(r, s) for s in STAGES]
    used = [set(i for f in p for i in f["lists"][0]) for p in panels]
    need(
        used[0] & used[1] == {NL, COLON}
        and not set(r["candidates"]) & (used[0] | used[1]),
        "across panels",
    )
    n = 0
    hashed = hashlib.sha256()
    with mp.get_context("spawn").Pool(
        8, initializer=_start, initargs=(path, r["candidates"])
    ) as workers:
        for i, (count, sha) in enumerate(
            workers.imap(_check, panels[0] + panels[1]), 1
        ):
            n += count
            hashed.update(sha)
            if i % 64 == 0:
                print(i, n, flush=True)
    need(n == 1536 * 4117, "all round trips")
    pre = dict(
        tokenizer=TOK_SHA,
        roles=ROLE_SHA,
        lists=schedule(r),
        round_trips=n,
        queries=1536 * 4115,
        keys=3072,
        ids_sha256=hashed.hexdigest(),
    )
    save(out / "roundtrip.json", pre)
    print(pre)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("tokenizer", type=Path)
    cli.add_argument("out", type=Path)
    a = cli.parse_args()
    prepare(a.tokenizer, a.out)
