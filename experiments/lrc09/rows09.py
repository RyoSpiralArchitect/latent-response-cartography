"""On-disk formats and technical checks. No fitting and no outcome gates."""

import csv
import gzip
import io
import itertools
import json
import math
import re
from contextlib import contextmanager, ExitStack
from pathlib import Path

import plan09 as p
from plan09 import need

SOLO = "solo.csv.gz"
COS = "cosines.csv.gz"
SAME = "same.csv.gz"
ALL = "distances.csv.gz"
KEYS = "keys.csv.gz"
XYZ = "places.csv.gz"
ROWS = "responses.csv.gz"
LIMIT = 1e-8
VOCAB = 50304
COLUMNS = {
    SOLO: "bos id word top token runner logit1 logit2 margin",
    COS: "a b full pc30 pc8",
    SAME: "a b js",
    ALL: "a b js bos_js",
    KEYS: "key id full pc30",
    XYZ: "id " + " ".join(f"x{i + 1}" for i in range(30)),
    ROWS: "pair context id odds0 top0 odds1 top1 js",
}
FILES = (SOLO, COS, SAME, ALL, KEYS, XYZ, "selection.json")


@contextmanager
def output(folder, name):
    with ExitStack() as stack:
        raw = stack.enter_context((Path(folder) / name).open("xb"))
        z = stack.enter_context(
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0, compresslevel=5)
        )
        f = stack.enter_context(io.TextIOWrapper(z, encoding="ascii", newline=""))
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(COLUMNS[name].split())
        yield writer


def table(folder, name):
    with gzip.open(Path(folder) / name, "rt", encoding="ascii", newline="") as f:
        rows = csv.reader(f, strict=True)
        header = COLUMNS[name].split()
        need(next(rows) == header, name + " header")
        for r in rows:
            need(len(r) == len(header), name + " row length")
            yield r


def checked(folder, name, expected):
    for row, index in zip(table(folder, name), expected, strict=True):
        n = len(index)
        need(tuple(map(int, row[:n])) == index, (name, index, row[:n]))
        yield index, row[n:]


def real(values, maximum=None):
    out = list(map(float, values))
    need(
        all(math.isfinite(x) and (maximum is None or abs(x) <= maximum) for x in out),
        "invalid real",
    )
    return out


def js(v):
    x = float(v)
    need(0 <= x <= math.log(2) + 1e-12, "JS range")
    return x


def solo_table(folder, r):
    tokens = {}
    out = [{}, {}]
    words = {}
    for (bos, i), row in checked(
        folder, SOLO, itertools.product((0, 1), sorted(r["candidates"]))
    ):
        name, top, token, second, v, w, m = row
        word, raw = json.loads(name), json.loads(token)
        a, b = int(top), int(second)
        need(
            re.fullmatch("Ġ[A-Z][a-z]{1,17}", word)
            and words.setdefault(i, word) == word,
            "word spelling",
        )
        need(0 <= a < VOCAB and 0 <= b < VOCAB and a != b, "solo leaders")
        need(isinstance(raw, str) and tokens.setdefault(a, raw) == raw, "token label")
        v, w, m = real([v, w, m])
        need(m == v - w and m > 0, "solo margin")
        out[bos][i] = (a, raw, m)
    need(len(set(words.values())) == len(words), "duplicate candidate")
    return words, out


def prompts(r, s, ids):
    for fr in p.panel(r, s):
        for i in ids + fr["keys"]:
            yield fr["k"], fr["c"], i


def responses(folder, r, s, ids):
    for key, row in checked(folder, ROWS, prompts(r, s, ids)):
        a, b = real([row[0], row[2]])
        x, y = int(row[1]), int(row[3])
        need(0 <= x < VOCAB and 0 <= y < VOCAB, "leader range")
        yield key, (a, x, b, y, js(row[4]))


def data(s):
    return p.HERE / "data" / s


def sha(path, files):
    return {f: p.digest(Path(path) / f) for f in files}


def technical(folder, stage, r, ids, checks, inputs):
    # No gate is computed here. Each repeated comparison covers every output logit.
    if stage == "solo":
        need(inputs == 8230 and not checks, "solo budget")
        solo_table(folder, r)
        return
    lo = p.STAGES.index(stage) * p.N
    expected = list(itertools.product((lo, lo + p.N - 1), (0, 1), (0, 1)))
    n = len(ids) + 2
    for (k, c, m), row in zip(expected, checks, strict=True):
        need(
            row[:4] == [k, c, m, n] and 0 <= row[4] <= LIMIT and row[5] is True,
            "direct comparison",
        )
    need(inputs == 4 * p.N * n, "list budget")
    need(
        sum(1 for _ in responses(folder, r, stage, ids)) * 2 == inputs,
        "complete responses",
    )


def receipt(folder, stage, r, ids):
    folder = Path(folder)
    start, run = [p.read(folder / f) for f in ("start.json", "run.json")]
    need(all(run[k] == v for k, v in start.items()), "changed receipt")
    need(run["stage"] == stage and run["experiment"] == "LRC-09", "stage name")
    pre = p.read(p.HERE.parent / "lrc07/projection/data/run.json")
    for k in (
        "attention_softmax",
        "rotary_frequency",
        "lock_sha256",
        "weights_sha256",
        "tokenizer_sha256",
        "source_sha256",
        "platform",
        "python",
        "packages",
        "threads",
        "step",
        "device",
        "dtype",
        "radius",
    ):
        need(start[k] == pre[k], "environment " + k)
    need(
        run["panel_sha256"] == p.ROLE_SHA
        and run["inputs_sha256"] == fingerprint(r, stage, ids),
        "plan changed",
    )
    files = FILES if stage == "solo" else (ROWS,)
    need(run["sha256"] == sha(folder, files), "file receipt")
    technical(folder, stage, r, ids, run["direct"], run["prompts"])
    return run


def fingerprint(r, stage, ids):
    import hashlib

    if stage == "solo":
        inputs = [[i] for i in sorted(r["candidates"])]
        obj = inputs + [[0] + x for x in inputs]
    else:
        obj = dict(
            lists=p.panel(r, stage), queries=ids, append_keys=True, separator=p.COLON
        )
    return hashlib.sha256(p.encode(obj)).hexdigest()
