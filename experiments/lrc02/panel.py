"""LRC-02 layouts. Tokenizer and torch are needed only to rebuild the manifest."""

import csv
import hashlib
import json
import re
import sys
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "lrc01"
TOKENIZER = "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"
PANEL = "9c3793d1ebeec745ac6d5091b52fadbf4c067fcbb3df18b5dbadd17dfcb6f7eb"
SEED = 2026122102
REPS = 12
N_PROBE = 40
CELLS = tuple(product((1, -1), repeat=2))
QUERIES = ("a", "b", *(f"d{i}" for i in range(8)))
PAIRS = ("left", "right")
PROBES = ("mixed", "tail", "word", "spaces_old", "spaces_new")


def require(ok, label):
    if not ok:
        raise ValueError(label)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def encoded(plan):
    return (
        json.dumps(plan, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        + "\n"
    )


def order(items, name):
    return sorted(
        items,
        key=lambda i: hashlib.sha256(f"{SEED}/{name}/{i}".encode()).digest(),
    )


def exclusions():
    sys.path.insert(0, str(OLD))
    from design import archived

    old, legacy = archived()
    prior = json.loads((OLD / "panel.json").read_text())
    require(len(old) == 6620 and prior["legacy"] == legacy, "LRC-01 exclusions")
    for block in prior["blocks"]:
        for v in block.values():
            old.update(v if isinstance(v, list) else [v])
    with (OLD / "data/byte/prefix.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            old.update(map(int, r["ids"].split()))
    for r in json.loads((OLD / "data/byte/tokens.json").read_text()):
        old.add(r["id"])
    require(len(old) == 10670, "archive coverage")
    return old


def fragments(tok, old):
    # Invert the byte alphabet used by this pinned ByteLevel tokenizer.
    literal = {*range(33, 127), *range(161, 173), *range(174, 256)}
    symbols = {chr(i): i for i in literal}
    symbols.update(
        {chr(256 + k): i for k, i in enumerate(sorted(set(range(256)) - literal))}
    )
    raw = {i: bytes(symbols[s] for s in tok.id_to_token(i)) for i in range(2, 50254)}
    tails = {b[0]: i for i, b in raw.items() if len(b) == 1 and 128 <= b[0] < 192}
    require(len(tails) == 64 and tails[129] == 212, "byte alphabet")
    fresh = {b: i for b, i in tails.items() if i not in old}
    require(len(fresh) == 44, "fresh tails")
    merged = {}
    for i, b in raw.items():
        if i in old or len(b) > 3 or b[0] < 194:
            continue
        try:
            chars = {v: (b + bytes([t])).decode("utf-8") for t, v in fresh.items()}
        except UnicodeDecodeError:
            continue
        if any(len(s) != 1 for s in chars.values()):
            continue
        ids = {v: tok.encode(s).ids for v, s in chars.items()}
        if all(z == [i, v] or len(z) == 1 for v, z in ids.items()):
            merged[i] = {v: z[0] for v, z in ids.items() if len(z) == 1}
    require(len(merged) == 237, "partial-token inventory")
    return raw, fresh, merged


def panels(plan):
    """Yield (frame, family, X, Y, arm -> (demo bridge, query bridge))."""
    for k, f in enumerate(plan["frames"]):
        a, u = f["ascii"], f["demo"]
        group = plan["groups"][k // REPS]
        p = f["prefix"]
        for side, name in enumerate(PAIRS):
            i = 2 * side
            x, y = group[i : i + 2]
            # Both comparisons use exactly the same four prefixes across sides.
            tests = {
                "merge_x": p[i],
                "merge_y": p[i + 1],
                "both_x": p[2 - i],
                "both_y": p[3 - i],
                "ascii": a,
            }
            arms = {tag: (u, t) for tag, t in tests.items()}
            arms.update({"all_" + tag: (t, t) for tag, t in tests.items()})
            arms.update(same=(u, u), direct=(None, None))
            yield k, name, x, y, arms
    for k, f in enumerate(plan["probes"]):
        a, b, u, v = (f[w] for w in ("ascii", "ascii2", "demo", "other"))
        w, z = f["words"]
        s, t = f["spaces"]
        pairs = [(212, 25967), (212, f["tail"]), (w, z), (s, z), (t, z)]
        arms = dict(
            aa=(a, a),
            ab=(a, b),
            au=(a, u),
            ua=(u, a),
            uu=(u, u),
            uv=(u, v),
            direct=(None, None),
        )
        for name, (x, y) in zip(PROBES, pairs, strict=True):
            yield k, name, x, y, arms


def frame(plan, k, name):
    return plan["frames" if name in PAIRS else "probes"][k]


def prompts(f, x, y, bridges, m, o):
    """Keep [key, bridge, candidate, F, F, F] and [query, bridge] positions fixed."""
    demo, test = bridges
    require((m, o) in CELLS and (demo is None) == (test is None), "illegal layout")
    a, b, *ds = f["keys"]
    values = (x, y)[::m]
    ids = []
    for j, i in enumerate([0, 1][::o] * 2):
        ids.append((a, b)[i])
        if demo is not None:
            ids.append(demo)
        ids.extend([values[i], *f["fill"][3 * j : 3 * j + 3]])
    return [ids + [q] + ([] if test is None else [test]) for q in (a, b, *ds)]


# Consecutive pairs of arms are scored in a single batch. JS is between
# corresponding full distributions, attached to the second arm in each pair.
MATCHES = (
    ("merge_x", "both_x"),
    ("merge_y", "both_y"),
    ("all_merge_x", "all_both_x"),
    ("all_merge_y", "all_both_y"),
    ("ascii", "same"),
    ("all_ascii",),
    ("direct",),
)
CONTROL = (("aa", "au"), ("ua", "uu"), ("ab",), ("uv",), ("direct",))
COLUMNS = (
    "k",
    "family",
    "arm",
    "m",
    "o",
    "query",
    "lo",
    "logpx",
    "logpy",
    "rankx",
    "ranky",
    "top",
    "logptop",
    "js",
)
ROWS = 182720
INPUTS = "f24c74d38e22894f0c42d02bfb8f5a28bb366522118cbd5ce57a5b12c9d062dd"
MODEL = "737de0ce1e32a9559925b452921cdea0b12d3932133b6b0b70b61a351b9f6272"
LOCK = "528899045ec0000c28607718a60e2a18572b352b1917afb9d1438b7c9ecca153"


def batches(plan):
    for k, name, x, y, arms in panels(plan):
        f = frame(plan, k, name)
        for tags in MATCHES if name in PAIRS else CONTROL:
            rows = []
            for tag in tags:
                for m, o in CELLS:
                    seqs = prompts(f, x, y, arms[tag], m, o)
                    rows.extend(
                        ((k, name, tag, m, o, q), seq)
                        for q, seq in zip(QUERIES, seqs, strict=True)
                    )
            yield x, y, rows


def inputs_hash(rows, h):
    for _, seq in rows:
        h.update((" ".join(map(str, seq)) + "\n").encode("ascii"))


def manifest():
    p = HERE / "panel.json"
    require(digest(p) == PANEL, "manifest digest")
    return json.loads(p.read_bytes())


def generate(tokenizer):
    from tokenizers import Tokenizer

    require(digest(tokenizer) == TOKENIZER, "tokenizer digest")
    tok = Tokenizer.from_file(str(tokenizer))
    old = exclusions()
    raw, fresh, merged = fragments(tok, old)
    words = []
    ascii_ids = []
    spaces = {}
    for i in range(2, 50254):
        if i in old:
            continue
        s = tok.decode([i])
        if re.fullmatch(" [a-z]{3,8}", s) and tok.encode(s).ids == [i]:
            words.append(i)
        elif re.fullmatch(r"[!?.,:;/|~*+=^%$#@<>()[\]{}_-]", s):
            ascii_ids.append(i)
        elif re.fullmatch(" {2,}", s):
            z = tok.encode(s).ids
            if len(z) == 1 and z[0] not in old and z[0] != i and tok.decode(z) == s:
                spaces[i] = z[0]
    require(len(words) == 10591 and len(spaces) == 10, "word/space inventory")
    pool = iter(order(words, "words"))

    def context(key):
        a, b = order(ascii_ids, key)[:2]
        return dict(
            keys=[next(pool) for _ in QUERIES],
            fill=[next(pool) for _ in range(12)],
            ascii=a,
        ), b

    def choices(group, x):
        # A single-token round trip must preserve the code point, too.
        return [
            i
            for i, m in merged.items()
            if set(m).intersection(group) == {x} and raw[m[x]] == raw[i] + raw[x]
        ]

    for draw in range(1000):
        tails = [fresh[t] for t in order(fresh, f"tails/{draw}")]
        groups = [tails[j : j + 4] for j in range(0, len(tails), 4)]
        if all(len(choices(group, x)) >= 2 for group in groups for x in group):
            break
    else:
        raise ValueError("no balanced partition")
    frames, probes = [], []
    for g, group in enumerate(groups):
        by_tail = [order(choices(group, x), f"test/{g}/{x}") for x in group]
        demos = order(
            [i for i, m in merged.items() if not set(m).intersection(group)],
            f"demo/{g}",
        )
        for r in range(REPS):
            f, _ = context(f"ascii/{g}/{r}")
            ps = [p[r % len(p)] for p in by_tail]
            frames.append(
                dict(
                    **f,
                    demo=demos[r],
                    prefix=ps,
                    merged=[merged[i][x] for i, x in zip(ps, group, strict=True)],
                )
            )

    for k in range(N_PROBE):
        x = order(tails, "probe_tail")[k]
        both = [
            i
            for i, m in merged.items()
            if x not in m and tok.encode((raw[i] + raw[212]).decode()).ids == [i, 212]
        ]
        f, b = context(f"control/{k}")
        # A combining mark can normalize the last letter of the preceding key.
        # Check all keys and both endings, even for the secondary panel.
        eligible = [
            i
            for i in order(both, f"probe/{k}")
            if all(
                tok.encode(tok.decode([q, i, z])).ids == [q, i, z]
                for q in f["keys"]
                for z in (212, x)
            )
        ]
        u, v = eligible[:2]
        s = order(spaces, "spaces")[k % len(spaces)]
        probes.append(
            dict(
                **f,
                ascii2=b,
                demo=u,
                other=v,
                tail=x,
                spaces=[s, spaces[s]],
                words=[next(pool), next(pool)],
            )
        )
    leads = {i for f in frames for i in [*f["prefix"], f["demo"]]}
    leads.update(i for f in probes for i in [f["demo"], f["other"]])
    plan = dict(
        seed=SEED,
        partition=draw,
        excluded=len(old),
        groups=groups,
        frames=frames,
        probes=probes,
        bytes={str(i): raw[i].hex() for i in leads | set(tails) | {212}},
    )
    check_encoding(plan, tok)
    return plan


def check_encoding(plan, tok):
    """Verify the complete primary sequences under each possible continuation."""
    for k, name, x, y, arms in panels(plan):
        f = frame(plan, k, name)
        if name == "tail":
            for tag in ("uu", "uv"):
                for m, o in CELLS:
                    for seq in prompts(f, x, y, arms[tag], m, o):
                        for z in (x, y):
                            string = tok.decode(seq + [z])
                            require(
                                "\ufffd" not in string
                                and tok.encode(string).ids == seq + [z],
                                "ID 212 probe boundary",
                            )
        if name not in PAIRS:
            continue
        offsets = (0, 1) if name == "left" else (2, 3)
        for tag in ("merge_x", "merge_y", "both_x", "both_y", "same", "ascii"):
            for m, o in CELLS:
                seqs = prompts(f, x, y, arms[tag], m, o)
                # The demonstration prefix is identical for all ten queries.
                stem = seqs[0][:-2]
                text = tok.decode(stem)
                require(
                    "\ufffd" not in text and tok.encode(text).ids == stem,
                    "demo boundary",
                )
                for q, seq in zip(f["keys"], seqs, strict=True):
                    p = seq[-1]
                    if tag == "ascii":
                        require(
                            tok.encode(tok.decode(seq)).ids == seq, "ASCII boundary"
                        )
                        continue
                    for z, j in zip((x, y), offsets, strict=True):
                        target = [f["merged"][j]] if f["prefix"][j] == p else [p, z]
                        tail = tok.decode([p, z])
                        require(
                            len(tail) == 1 and tail != "\ufffd", "invalid completion"
                        )
                        require(tok.decode(target) == tail, "merged character changed")
                        full = text + tok.decode([q]) + tail
                        require(
                            tok.encode(full).ids == stem + [q] + target,
                            f"encoding drift {k} {name} {tag} {q} {p} {z}",
                        )


if __name__ == "__main__":
    print(encoded(generate(Path(sys.argv[1]))), end="")
