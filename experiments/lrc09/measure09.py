"""Run one stage once with the pinned 07c runner. Never calculate a list score here."""

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan09 as p
import rows09 as io
import pool09
import space09
import stock09
from plan09 import need
from judge09 import FEWEST

sys.path.insert(0, str(p.HERE.parent / "lrc06"))
import model06 as pinned

SEED = 209000009
PROTOCOL = "a4c555dd85cb008ccdcdde49d9a652ec0a0cc1a3"


def valid(z, n):
    need(
        z.shape == (n, 50304)
        and z.dtype == t.float64
        and z.device.type == "cpu"
        and bool(t.isfinite(z).all()),
        "logits",
    )
    top = z.topk(2, dim=-1)
    need(bool((top.values[:, 0] > top.values[:, 1]).all()), "tied maximum")
    return top


def js_batches(logp, pairs):
    it = iter(pairs)
    while block := list(itertools.islice(it, 64)):
        a, b = zip(*block, strict=True)
        distances = pinned.c.js(logp[list(a)], logp[list(b)])
        yield from zip(block, distances.tolist(), strict=True)


def solo_logits(model, tokenizer, candidates, out):
    vocab = {v: k for k, v in p.read(tokenizer)["model"]["vocab"].items()}
    keep = []
    logs = []
    with io.output(out, io.SOLO) as writer:
        for bos in (0, 1):
            values = []
            for j in range(0, len(candidates), 64):
                batch = candidates[j : j + 64]
                seq = t.tensor([[0] * bos + [w] for w in batch])
                z = model(input_ids=seq, use_cache=False, logits_to_keep=1).logits[
                    :, -1
                ]
                tops = valid(z, len(batch))
                for w, (x, y), (a, b) in zip(
                    batch, tops.indices.tolist(), tops.values.tolist(), strict=True
                ):
                    token = vocab.get(x, "")
                    writer.writerow(
                        [
                            bos,
                            w,
                            json.dumps(vocab[w]),
                            x,
                            json.dumps(token),
                            y,
                            a,
                            b,
                            a - b,
                        ]
                    )
                    if not bos and pool09.kept(token, a - b):
                        keep.append((w, x, token.startswith("Ġ")))
                values.append(z.log_softmax(1))
            lp = t.cat(values)
            need(bool(t.isfinite(lp).all()), "solo log probabilities")
            logs.append(lp)
    return keep, logs


def geometry(space, r, candidates, keep, logs, out):
    ids = [w for w, _, _ in keep]
    top = np.array([v for _, v, _ in keep])
    begins = np.array([v for _, _, v in keep], bool)
    pos = {w: i for i, w in enumerate(candidates)}
    views = space.closeness(ids)
    with io.output(out, io.COS) as writer:
        for a, b in itertools.combinations(range(len(ids)), 2):
            writer.writerow([ids[a], ids[b], *(float(m[a, b]) for m in views)])
    shared = np.zeros((len(ids), len(ids)))
    pairs = (
        (a, b)
        for a, b in itertools.combinations(range(len(ids)), 2)
        if top[a] == top[b]
    )
    with io.output(out, io.SAME) as writer:
        for (a, b), d in js_batches(logs[0][[pos[i] for i in ids]], pairs):
            shared[a, b] = shared[b, a] = d
            writer.writerow([ids[a], ids[b], d])
    four, missed = pool09.sets(views, top, begins, shared)
    sets = [[ids[i] for i in row] for row in four]
    chosen = sum(sets, [])
    with io.output(out, io.ALL) as writer:
        by_id = sorted(chosen)

        def distances(lp):
            return js_batches(
                lp[[pos[i] for i in by_id]],
                itertools.combinations(range(len(by_id)), 2),
            )

        for ((a, b), v), (ab, w) in zip(*map(distances, logs), strict=True):
            need((a, b) == ab, "word pair")
            writer.writerow([by_id[a], by_id[b], v, w])
    with io.output(out, io.XYZ) as writer:
        all_ids = chosen + r["keys"]
        for w, coords in zip(all_ids, space.strong(all_ids), strict=True):
            writer.writerow([w, *coords.tolist()])
    with io.output(out, io.KEYS) as writer:
        for k, m in zip(r["keys"], space.to_keys(chosen, r["keys"]), strict=True):
            for w, x in zip(chosen, m, strict=True):
                writer.writerow([k, w, *x.tolist()])
    p.save(out / "selection.json", dict(sets=sets, skipped=missed))
    return chosen


def read_lists(model, fr, words, check):
    """Reuse the 48-token cache without reusing any answer or query computation."""
    net = model.gpt_neox
    before = t.tensor(fr["lists"])
    qs = t.tensor([[w, p.COLON] for w in words + fr["keys"]])
    n = len(qs)
    cache = net(input_ids=before, use_cache=True).past_key_values
    need(cache.get_seq_length() == 48 and before.shape == (2, 48), "cache")
    readings = []
    errors = [0.0, 0.0]
    for chunk in qs.split(40):
        m = len(chunk)
        kv = copy.deepcopy(cache)
        kv.batch_repeat_interleave(m)
        tail = net(
            input_ids=chunk.repeat(2, 1), past_key_values=kv, use_cache=True
        ).last_hidden_state[:, -1]
        z = model.embed_out(tail)
        top = valid(z, 2 * m).indices[:, 0].view(2, m)
        x, y = fr["answers"]
        odds = (z[:, x] - z[:, y]).view(2, m)
        if check:
            for j, part in enumerate(z.split(m)):
                seq = t.cat([before[j].repeat(m, 1), chunk], dim=1)
                full = model(input_ids=seq, use_cache=False, logits_to_keep=1).logits[
                    :, -1
                ]
                leaders = valid(full, m).indices[:, 0]
                delta = float((part - full).abs().amax())
                errors[j] = max(errors[j], delta)
                matching = t.equal(top[j], leaders)
                need(
                    delta <= io.LIMIT and matching,
                    (
                        "logit comparison",
                        fr["k"],
                        fr["c"],
                        j,
                        len(readings),
                        delta,
                        matching,
                    ),
                )
        js = pinned.c.js(*z.log_softmax(1).split(m))
        readings.extend(
            zip(
                odds[0].tolist(),
                top[0].tolist(),
                odds[1].tolist(),
                top[1].tolist(),
                js.tolist(),
                strict=True,
            )
        )
    need(len(readings) == n, "list length")
    refs = (
        [[fr["k"], fr["c"], j, n, errors[j], True] for j in range(2)] if check else []
    )
    return readings, refs


def lists(model, r, stage, words, out, panels=None):
    panels = p.panel(r, stage) if panels is None else panels
    checks = []
    start = time.monotonic()
    count = 0
    with io.output(out, io.ROWS) as writer:
        for j, fr in enumerate(panels):
            data, ref = read_lists(
                model, fr, words, fr["k"] in (panels[0]["k"], panels[-1]["k"])
            )
            checks.extend(ref)
            for w, row in zip(words + fr["keys"], data, strict=True):
                writer.writerow([fr["k"], fr["c"], w, *row])
                count += 2
            if (j + 1) % 16 == 0 or j < 2:
                print(
                    stage,
                    j + 1,
                    len(panels),
                    count,
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
    return checks, count


def admitted(stage, r):
    if stage == "solo":
        return [], {}
    import select09

    words = select09.audit(io.data("solo"), r)
    need(len(words) >= FEWEST * 4, "insufficient quartets")
    deps = dict(selection_sha256=p.digest(io.data("solo") / "run.json"))
    if stage == "confirm":
        from audit09 import audit_find

        result = audit_find(r, words)
        need(result["gate"]["go on"], "FIND gate")
        deps["find_sha256"] = p.digest(io.data("find") / "run.json")
        deps["locked_sha256"] = p.digest(io.data("find") / "locked.json")
    return words, deps


@t.inference_mode()
def run(stage, weights, tokenizer, out):
    weights, tokenizer, out = (x.resolve() for x in (weights, tokenizer, out))
    need(not io.data(stage).exists(), "stage already archived")
    r = p.inventory()
    need(
        stock09.roles(tokenizer) == r and p.digest(tokenizer) == p.TOK_SHA,
        "tokenizer or roles drift",
    )
    need(p.read(p.HERE / "roundtrip.json")["lists"] == p.schedule(r), "schedule drift")
    words, deps = admitted(stage, r)
    model, receipt = pinned.begin(
        weights,
        tokenizer,
        out,
        SEED,
        "LRC-09",
        stage=stage,
        plan_commit=PROTOCOL,
        panel_sha256=p.ROLE_SHA,
        inputs_sha256=io.fingerprint(r, stage, words),
        **deps,
    )
    previous = p.read(p.HERE.parent / "lrc07/projection/data/run.json")
    for field in (
        "weights_sha256",
        "tokenizer_sha256",
        "lock_sha256",
        "packages",
        "python",
        "platform",
        "threads",
        "device",
        "source_sha256",
        "radius",
        "dtype",
        "attention_softmax",
        "rotary_frequency",
        "step",
    ):
        need(receipt[field] == previous[field], "07c " + field)
    print("Preflight passed", stage, flush=True)
    if stage == "solo":
        candidates = sorted(r["candidates"])
        keep, logs = solo_logits(model, tokenizer, candidates, out)
        io.solo_table(out, r)
        print("Single-input readouts complete", flush=True)
        geometry(space09.Space(weights), r, candidates, keep, logs, out)
        checks, count, files = [], 2 * len(candidates), io.FILES
    else:
        checks, count = lists(model, r, stage, words, out)
        files = (io.ROWS,)
    io.technical(out, stage, r, words, checks, count)
    pinned.finish(receipt, files, prompts=count, direct=checks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("stage", choices=("solo", *p.STAGES))
    for k in ("weights", "tokenizer", "out"):
        cli.add_argument(k, type=Path)
    run(**vars(cli.parse_args()))
