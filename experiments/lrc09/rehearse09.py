"""Dry run of row transport and indexing. Only invented logits, toy distributions and synthetic responses."""

import json
import sys
import tempfile
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure09 as m
import source09 as src
import select09 as sel
import audit09
import audit_details09
import score09 as score
from measure09 import p, io, need


def solo(embedding, tokenizer, path, r):
    """Use 32 artificial outcome categories, plus negative cases. No checkpoint forward pass."""
    candidates = sorted(r["candidates"])
    vocab = {v: k for k, v in p.read(tokenizer)["model"]["vocab"].items()}
    keep = []
    logs = []
    rng = np.random.default_rng(209021)
    with io.output(path, io.SOLO) as writer:
        for bos in (0, 1):
            z = torch.from_numpy(rng.normal(size=(len(candidates), 32)))
            for j, w in enumerate(candidates):
                if j >= 750:
                    z[j, 31] = 20.0
                a, b = z[j].topk(2).indices.tolist()
                u, v = z[j, a].item(), z[j, b].item()
                x, y = [r["answers"][k] if k != 31 else p.COLON for k in (a, b)]
                token = vocab[x]
                writer.writerow(
                    [bos, w, json.dumps(vocab[w]), x, json.dumps(token), y, u, v, u - v]
                )
                if bos == 0 and m.pool09.kept(token, u - v):
                    keep.append((w, x, token.startswith("Ġ")))
            logs.append(z.log_softmax(1))
    io.technical(path, "solo", r, [], [], 8230)
    ids = m.geometry(embedding, r, candidates, keep, logs, path)
    _, values = io.solo_table(path, r)
    replayed, stats = sel.geometry(path, r, values)
    need(replayed == ids and stats["go_on"], "mock selection")
    print("Toy selection", stats, flush=True)
    return ids


def write_fake(path, r, stage, d):
    rng = np.random.default_rng(209022 + p.STAGES.index(stage))
    with io.output(path, io.ROWS) as writer:
        for fr in p.panel(r, stage):
            if fr["c"] == 0:
                common = np.asarray(d.places)[:, :12] @ rng.normal(size=12)
                common = common / common.std()
            half = 0.4 * rng.normal() + common + 0.6 * rng.normal(size=len(common))
            for w, h in zip(d.ids + fr["keys"], [*half, 10.0, -10.0], strict=True):
                writer.writerow([fr["k"], fr["c"], w, h, 55, -h, 56, 0.02])
    io.technical(
        path,
        stage,
        r,
        d.ids,
        [
            [k, c, j, len(d.ids) + 2, 0.0, True]
            for k in (p.panel(r, stage)[0]["k"], p.panel(r, stage)[-1]["k"])
            for c in range(2)
            for j in range(2)
        ],
        4 * p.N * (len(d.ids) + 2),
    )
    data = src.stage(r, stage, d.ids)
    alternative = audit09.source(r, stage, d.ids)
    need(data == alternative, "assignment sign and indexing")
    return data


def rehearse(weights, tokenizer, root):
    r = p.inventory()
    io.data = lambda s: root / s
    for s in ("solo", "find", "confirm"):
        io.data(s).mkdir()
    ids = solo(m.space09.Space(weights), tokenizer, io.data("solo"), r)
    d = src.dictionary(r, ids)
    f = write_fake(io.data("find"), r, "find", d)
    lock, maps = score.fit_find(d, f)
    need(lock["gate"]["go on"], "mock FIND")
    first = audit09.replay_find(d, f, lock)
    score.write_maps(io.data("find"), maps)
    audit09.map_file(io.data("find"), first["weights"])
    out = io.data("confirm")
    c = write_fake(out, r, "confirm", d)
    result, rows, bins = score.confirm(d, f, c, lock, maps)
    need(result["gate"]["go on"], "mock CONFIRM")
    err = audit09.replay_confirm(d, c, lock, first, result)
    score.write_table(
        out / "ends.csv",
        "kind i j word_i word_j top_i top_j find confirm cosine js",
        rows,
    )
    score.write_table(
        out / "bins.csv",
        "bin min_weight max_weight n agree same_n same_agree other_n other_agree",
        bins,
    )
    x = audit09.a.sides(audit09.fits.apply(c, result["linear"], lock["own"], False))
    audit_details09.tables(out, d, x, first, lock)
    print("Toy transport and tables checked, largest score difference", err)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as root:
        rehearse(Path(sys.argv[1]), Path(sys.argv[2]), Path(root))
