"""Evaluate prescribed queries and every detected branch on the frozen lattice."""

import argparse
import copy
import csv
from contextlib import ExitStack
from collections import Counter
import itertools
from pathlib import Path
import sys
import time

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plan as q
from plan import a, old, require
import placement as g
import transitions as tr

m = g.m
c = m.c
VECTORS = q.HERE / "vectors.json"
CAP = 64
# Each task is (local column, path, tick). Each tensor contains positive then negative.


class Prefix:
    def __init__(self, model, fr, plane, arm):
        self.model = model
        self.net = model.gpt_neox
        self.x, self.y, marker = fr["names"]
        self.pc = plane
        ids = t.tensor([old.stem(fr, "short", (arm, *cell)) for cell in a.r.CELLS])
        self.prefix = c.embed(self.net, ids, plane.anc)
        self.marker = self.net.embed_in(t.tensor(marker))
        self.base = self.net(inputs_embeds=self.prefix, use_cache=True).past_key_values
        require(self.base.get_seq_length() == 48 and marker == 27, "prefix")
        self.memo = {}

    def compose(self, tasks):
        entries = []
        for _, path, k in tasks:
            if (path, k) not in self.memo:
                self.memo[path, k] = self.pc.point(path, k)
            entries.append(self.memo[path, k])
        x = t.cat(entries)
        j = t.tensor([key[0] for key in tasks]).repeat_interleave(2)
        return j, t.stack([x, self.marker.expand_as(x)], dim=1)

    def forward(self, tasks):
        j, tail = self.compose(tasks)
        cache = copy.deepcopy(self.base)
        cache.batch_select_indices(j)
        h = self.net(
            inputs_embeds=tail, past_key_values=cache, use_cache=True
        ).last_hidden_state[:, -1]
        z = self.model.embed_out(h)
        require(
            z.shape == (2 * len(tasks), 50304)
            and z.dtype == t.float64
            and bool(t.isfinite(z).all()),
            "logit size",
        )
        return z

    def dense(self, tasks, actual):
        j, tail = self.compose(tasks)
        full = t.cat((self.prefix[j], tail), dim=1)
        ref = self.model(inputs_embeds=full, use_cache=False, logits_to_keep=1).logits[
            :, -1
        ]
        delta = c.compare(actual, ref)
        require(
            t.equal(
                (actual[:, self.x] - actual[:, self.y]).sign(),
                (ref[:, self.x] - ref[:, self.y]).sign(),
            ),
            "two choices",
        )
        return delta

    def read(self, tasks):
        z = self.forward(tasks)
        top = z.topk(2)
        require(bool((top.values[:, 0] > top.values[:, 1]).all()), "leader tie")
        lp = z.log_softmax(1)
        scores = (z[:, self.x] - z[:, self.y]).view(-1, 2).tolist()
        leaders = top.indices[:, 0].view(-1, 2).tolist()
        js = c.js(lp[::2], lp[1::2]).tolist()
        return [tr.Pair(*v, *w, d) for v, w, d in zip(scores, leaders, js, strict=True)]

    def detail(self, z):
        """Keep two leaders and the best ID outside X/Y, even when both answers lead."""
        x, y = self.x, self.y
        v, ind = z.topk(3)
        best = t.maximum(z[:, x], z[:, y])
        require(bool((v[:, 0] > v[:, 1]).all()), "leader tie at boundary")
        keep = (ind != x) & (ind != y)
        idx = keep.long().argmax(dim=1, keepdim=True)
        other = ind.gather(1, idx).flatten()
        over = best - v.gather(1, idx).flatten()
        return list(
            zip(
                (z[:, x] - z[:, y]).tolist(),
                ind[:, 0].tolist(),
                ind[:, 1].tolist(),
                (v[:, 0] - v[:, 1]).tolist(),
                other.tolist(),
                over.tolist(),
                strict=True,
            )
        )

    def brackets(self, items, labels, records, emit):
        tasks = [(j, path, h) for j, path, k in items for h in (k, k + 1)]
        z = self.forward(tasks)
        parts = self.detail(z)
        logp = z.log_softmax(1).reshape(-1, 2, 2, 50304)
        jump = c.js(logp[:, 0].flatten(0, 1), logp[:, 1].flatten(0, 1)).tolist()
        maxerr = 0.0
        for n, (j, path, k) in enumerate(items):
            trial = labels[j].trial
            for side in range(2):
                start = parts[4 * n + side]
                end = parts[4 * n + 2 + side]
                for h, detail in ((k, start), (k + 1, end)):
                    prev = records[j, path][h]
                    err = abs(detail[0] - prev[side])
                    require(
                        err <= 1e-8
                        and tr.sign(detail[0]) == tr.sign(prev[side])
                        and detail[1] == prev[side + 2],
                        "bracket replay",
                    )
                    maxerr = max(maxerr, err)
                emit((trial, path, k, side, jump[2 * n + side], *start, *end))
        return maxerr


def acquire(ctx, labels, paths, quota, cap=q.MAX_ADD):
    records = {(j, p): {} for j in range(len(labels)) for p in paths}

    def take(keys):
        for batch in itertools.batched(keys, CAP):
            for (j, path, k), row in zip(batch, ctx.read(batch), strict=True):
                row.valid(labels[j].X, labels[j].Y)
                out = records[j, path]
                require(k not in out, "duplicate")
                out[k] = row

    take((j, path, k) for j, path in records for k in labels[j].ticks(path))
    edges = {
        key: tr.changes(obs, labels[key[0]].ticks(key[1]))
        for key, obs in records.items()
    }
    for depth in range(10):
        todo = [(j, path, k) for (j, path), e in edges.items() for k in tr.requested(e)]
        if not todo:
            break
        quota["refinements"] += len(todo)
        require(quota["refinements"] <= cap, "refinement budget")
        take(todo)
        edges = {key: tr.descend(records[key], e) for key, e in edges.items()}
    found = []
    for (j, path), obs in records.items():
        starts = tr.verify_lattice(obs, labels[j].deep(path))
        found.extend((j, path, k) for k in starts)
    quota["brackets"] += len(found)
    require(quota["brackets"] <= q.MAX_EDGES, "bracket budget")
    return records, found


def check_direct(ctx, labels, paths, obs, found):
    lab = labels[0]
    key = lab.plane, lab.style, lab.frame
    index = q.full_index(*key)
    for path in paths:
        batches = []
        if index is not None:
            batches.append(("grid", index, (0, q.LIMIT // 2, q.LIMIT)))
        if lab.frame == 0:
            first = next(((j, k) for j, p, k in found if p == path), None)
            if first is not None:
                j, k = first
                batches.append(("edge", j, (k, k + 1)))
        for kind, j, ticks in batches:
            tasks = [(j, path, k) for k in ticks]
            z = ctx.forward(tasks)
            err = ctx.dense(tasks, z)
            odds = (z[:, ctx.x] - z[:, ctx.y]).view(-1, 2).tolist()
            leaders = z.argmax(1).view(-1, 2).tolist()
            for k, lo, top in zip(ticks, odds, leaders, strict=True):
                row = obs[j, path][k]
                tr.Pair(*lo, *top, row.js).compare(row)
            yield [*key, path, kind, j, ticks[0], len(ticks) * 2, err]


def previous(lab, path, observations):
    if lab.style == "hold" or path not in q.LOOKUP:
        return
    book = q.archive()[1]
    idx = lab.split_trial if path == "split" else lab.trial
    method = "turn" if path == "turn" else "read"
    for tick, pos in zip((0, q.LIMIT), q.LOOKUP[path], strict=True):
        yield observations[tick].compare(tr.Pair(*book[idx][pos + "_" + method]))


def collect(ctx, labels, paths, quota, writers, direct, cap):
    records, found = acquire(ctx, labels, paths, quota, cap)
    direct.extend(check_direct(ctx, labels, paths, records, found))
    for batch in itertools.batched(found, CAP // 2):
        err = ctx.brackets(batch, labels, records, writers["close.csv"].writerow)
        quota["max_bracket_dL"] = max(quota["max_bracket_dL"], err)
    for (j, path), obs in records.items():
        lab = labels[j]
        for dl, dj in previous(lab, path, obs):
            quota["overlap"] += 1
            quota["max_abs_L"] = max(quota["max_abs_L"], dl)
            quota["max_abs_JS"] = max(quota["max_abs_JS"], dj)
        if lab.zero:
            ref = obs[0]
            for side in obs.values():
                require(
                    abs(side.pos - side.neg) <= 1e-8
                    and side.top_p == side.top_n
                    and side.js <= 1e-12,
                    "zero group",
                )
                ref.compare(side)
        quota["pairs"] += len(obs)
        writers[path + ".csv"].writerows((lab.trial, k, *obs[k]) for k in sorted(obs))


def counts(plan, quota, direct):
    fixed = sum(v[-2] for v in direct if v[4] == "grid")
    extra = sum(v[-2] for v in direct if v[4] == "edge")
    require(
        fixed == 720 and extra <= 11520 and quota["overlap"] == 3072 * 7 * 2,
        "reference count",
    )
    require(
        quota["pairs"]
        == plan["base_pairs"] + plan["dense_extra_pairs"] + quota["refinements"],
        "pair count",
    )
    total = quota["pairs"] * 2 + quota["brackets"] * 4 + 2 * (fixed + extra)
    require(total <= q.MAX_Q, "input budget")
    return dict(
        **quota,
        direct_prompts=fixed + extra,
        reference_cache_prompts=fixed + extra,
        total_prompts=total,
    )


@t.inference_mode()
def run(weights, tokenizer, out):
    tables, items, acts, info = q.manifest()
    planes, config = g.materialize(acts, items)
    require(VECTORS.read_bytes() == q.encode(config), "fixed vectors")
    model, meta = m.begin(
        weights,
        tokenizer,
        out,
        experiment="LRC-08B",
        **info,
        inventory_sha256=q.ev.sha(q.HERE / "inputs.json"),
        vectors_sha256=q.ev.sha(VECTORS),
    )
    require(meta["radius"] == config["radius"], "radius")
    direct = []
    # Charge both the dense pass and its separately batched cached reference.
    cap = min(
        q.MAX_ADD,
        (q.MAX_Q - 4 * q.MAX_EDGES - 2 * 12240) // 2
        - info["base_pairs"]
        - info["dense_extra_pairs"],
    )
    require(cap > 0, "budget reservation")
    quota = Counter(
        refinements=0, brackets=0, max_bracket_dL=0.0, max_abs_L=0.0, max_abs_JS=0.0
    )
    start = time.monotonic()
    with ExitStack() as stack:
        streams = {
            name: stack.enter_context(
                Path(name).open("x", encoding="ascii", newline="")
            )
            for name in q.FILES
        }
        writers = {
            name: csv.writer(fp, lineterminator="\n") for name, fp in streams.items()
        }
        for name, w in writers.items():
            w.writerow(
                {"labels.csv": q.Label._fields, "close.csv": q.CLOSE}.get(name, q.RAW)
            )
        for key in q.frames():
            writers["labels.csv"].writerows(items[key])
        streams["labels.csv"].flush()
        print("Fixed geometry, environment and templates verified", flush=True)
        for k, key in enumerate(q.frames(), 1):
            i, style, f = key
            for arm in ("map", "split"):
                subset = [
                    path for path in q.PATHS if (path == "split") == (arm == "split")
                ]
                ctx = Prefix(model, tables[key], planes[i], arm)
                collect(ctx, items[key], subset, quota, writers, direct, cap)
            if k % 10 == 0 or k == 1:
                for fp in streams.values():
                    fp.flush()
                print(f"{k}/960 frames, {time.monotonic() - start:.1f} s", flush=True)
    m.finish(
        meta,
        q.FILES,
        geometry=config["geometry"],
        vector_sha256=config["vector_sha256"],
        direct=direct,
        **counts(info, quota, direct),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for arg in ("weights", "tokenizer", "out"):
        cli.add_argument(arg, type=Path)
    opt = cli.parse_args()
    run(**vars(opt))
