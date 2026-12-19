"""LRC-00-B context stage. Block 3 slot exchange inside synthetic token-ID contexts.

Run from a copy under runs/ next to pilot.py, hashes.txt, 143000.safetensors and lrc00/*.csv.
See protocol.md for every fixed choice. FP64, CPU.
"""

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

import torch as t
from torch.nn.functional import normalize as unit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot as P

FAMILIES = ["C1", "C2", "C3", "K1", "K2", "K3", "O1", "O2"]
SHAPE = {  # length, 0-based slot
    "C1": (13, 5),
    "C2": (27, 9),
    "C3": (12, 4),
    "K1": (14, 13),
    "K2": (27, 26),
    "K3": (21, 20),
    "O1": (15, 6),
    "O2": (15, 2),
}
SAMPLES = 8
# "smoke" checks the mechanics on 8 pairs with frames that neither stage uses.
FRAME_SEED = {"explore": 31000, "confirm": 62000, "smoke": 90000}
RECIPES = ["full", "pc1", "rest", "flip", "rand", "donor"]
TOLERANCE = 1e-9


def column(name, col):
    with (Path("lrc00") / name).open(newline="", encoding="utf-8") as f:
        return [r[col] for r in csv.DictReader(f)]


def lrc00_ids():
    """Vocabulary IDs used by LRC-00, read from the archived tables."""
    with (Path("lrc00") / "double.csv").open(newline="", encoding="utf-8") as f:
        rows = [
            r
            for r in csv.DictReader(f)
            if (r["condition"], r["mode"], r["t"]) == ("solo", "pc1", "1.0")
        ]
    rows.sort(key=lambda r: int(r["pair"]))
    assert [int(r["pair"]) for r in rows] == list(range(256))
    pairs = [(int(r["a"]), int(r["b"])) for r in rows]
    used = {i for p in pairs for i in p}
    assert len(used) == 512
    for name, col, count in [
        ("143000_paired.csv", "token", 64),
        ("pc_test.csv", "token", 64),
        ("prefix.csv", "token", 32),
    ]:
        ids = {int(v) for v in column(name, col) if v}
        assert len(ids) == count, name
        used |= ids
    return pairs, used


def rng_matches_archive(pairs):
    """Does this machine reproduce the swap.py sampling of the 512 IDs?"""
    omit = set()
    for seed, skip in [(20261218, True), (9201, False)]:
        g = t.Generator().manual_seed(seed)
        if skip:
            t.randn(64, 512, generator=g)
        omit.update((t.randperm(50275, generator=g)[:64] + 2).tolist())
    perm = (t.randperm(50275, generator=t.Generator().manual_seed(5566)) + 2).tolist()
    ids = [i for i in perm if i not in omit][:512]
    derived = [
        (ids[(k // 32) * 64 + k % 32], ids[(k // 32) * 64 + k % 32 + 32])
        for k in range(256)
    ]
    return derived == pairs


def confirm_ids(used):
    perm = (t.randperm(50275, generator=t.Generator().manual_seed(20261220)) + 2).tolist()
    ids = [i for i in perm if i not in used][:1024]
    assert len(set(ids)) == 1024
    return ids


def confirm_pairs(used):
    """The 512 confirmation pairs: the committed list, which must equal the sampling rule."""
    ids = confirm_ids(used)
    pairs = [(ids[k], ids[k + 512]) for k in range(512)]
    with Path("confirm_ids.csv").open(newline="", encoding="utf-8") as f:
        listed = [(int(r["a"]), int(r["b"])) for r in csv.DictReader(f)]
    if listed != pairs:
        raise SystemExit("confirm_ids.csv does not match the sampling rule on this machine")
    return pairs


def layout(family, sample):
    even = sample % 2 == 0
    first, second = (["a", "X"], ["b", "Y"]) if even else (["b", "Y"], ["a", "X"])
    query = "U" if even else "V"

    def F(n):
        return ["F"] * n

    seq = {
        "C1": F(4) + ["K", "S"] + F(6) + ["K"],
        "C2": F(8) + ["K", "S"] + F(16) + ["K"],
        "C3": ["R0", "R1", "R2", "R3", "S"] + F(3) + ["R0", "R1", "R2", "R3"],
        "K1": F(3) + first + F(3) + second + F(3) + ["S"],
        "K2": F(6) + first + F(8) + second + F(8) + ["S"],
        "K3": first + F(3) + second + F(3) + first + F(3) + second + F(3) + ["S"],
        "O1": F(2) + ["U", "Z"] + F(2) + ["S"] + F(2) + ["V", "W"] + F(3) + [query],
        "O2": F(2) + ["S"] + F(2) + ["U", "Z"] + F(2) + ["V", "W"] + F(3) + [query],
    }[family]
    assert (len(seq), seq.index("S")) == SHAPE[family], family
    assert seq.count("S") == 1
    return seq


def frame(family, sample, pool, seed, a, b):
    """Token IDs for the A run and the B run, and the two readout tokens per pair."""
    seq = layout(family, sample)
    g = t.Generator().manual_seed(seed)
    draw = iter(t.tensor(pool)[t.randperm(len(pool), generator=g)].tolist())
    named = {}
    cols_a, cols_b = [], []
    for sym in seq:
        if sym in ("a", "b", "S"):
            col_a = {"a": a, "b": b, "S": a}[sym]
            col_b = {"a": a, "b": b, "S": b}[sym]
        else:
            if sym == "F":
                tok = next(draw)
            else:
                if sym not in named:
                    named[sym] = next(draw)
                tok = named[sym]
            col_a = col_b = t.full_like(a, tok)
        cols_a.append(col_a)
        cols_b.append(col_b)
    if family[0] == "C":
        pos, neg = a, b
    elif family[0] == "K":
        pos, neg = t.full_like(a, named["X"]), t.full_like(a, named["Y"])
    else:
        right, wrong = ("Z", "W") if sample % 2 == 0 else ("W", "Z")
        pos, neg = t.full_like(a, named[right]), t.full_like(a, named[wrong])
    return t.stack(cols_a, 1), t.stack(cols_b, 1), pos, neg


def entropy(p):
    return -t.special.xlogy(p, p).sum(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=list(FRAME_SEED) + ["ids"], required=True)
    args = parser.parse_args()
    if args.stage == "ids":
        # Token IDs only. No model is loaded and nothing is measured.
        ids = confirm_ids(lrc00_ids()[1])
        P.save("confirm_ids.csv", [dict(pair=k, a=ids[k], b=ids[k + 512]) for k in range(512)])
        return
    if args.stage == "confirm" and os.environ.get("LRC00B_CONFIRM") != "frozen":
        raise SystemExit(
            "The confirmation frames run once, after the code and ID list are committed."
        )
    t.set_num_threads(int(os.environ.get("LRC_THREADS", "16")))
    start = time.time()
    m = P.model(143000).double()
    net = m.gpt_neox
    E = net.embed_in.weight
    R = E[2:50277].norm(dim=1).median()

    patch = {}

    def hook(mod, inputs, out):
        h = out[0] if isinstance(out, tuple) else out
        patch["seen"] = h[:, patch["slot"]].clone()
        if patch.get("state") is not None:
            h = h.clone()
            h[:, patch["slot"]] = patch["state"]
            return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h

    net.layers[2].register_forward_hook(hook)

    def run(ids, slot, state=None, embeds=None):
        patch.update(slot=slot, state=state)
        kw = dict(inputs_embeds=embeds) if embeds is not None else dict(input_ids=ids)
        h = net(use_cache=False, **kw).last_hidden_state
        logits = m.embed_out(h[:, [slot, h.shape[1] - 1]])
        return patch["seen"], logits

    # Axis: same procedure as swap.py. Random numbers are drawn in FP32.
    fit = (
        unit(t.randn(64, 512, generator=t.Generator().manual_seed(20261218))).to(E.dtype)
        * R
    )
    train, _ = run(None, 0, embeds=fit[:, None])
    _, s, V = t.linalg.svd(train - train.mean(0), full_matrices=False)
    v = V[0]
    axis_fraction = float(s[0] ** 2 / (s @ s))

    explore_pairs, used = lrc00_ids()
    confirm = confirm_ids(used)
    if args.stage == "confirm":
        pairs = confirm_pairs(used)
    else:
        pairs = explore_pairs[:8] if args.stage == "smoke" else explore_pairs
    samples = 2 if args.stage == "smoke" else SAMPLES
    N = len(pairs)
    a = t.tensor([p[0] for p in pairs])
    b = t.tensor([p[1] for p in pairs])
    pool = sorted(set(range(2, 50277)) - used - set(confirm))

    # One fixed off-axis direction per pair, shared by every frame.
    u = t.stack(
        [
            t.randn(512, generator=t.Generator().manual_seed(47000 + k))
            for k in range(N)
        ]
    ).to(E.dtype)
    u = unit(u - (u @ v)[:, None] * v)

    rows, checks = [], []
    for f, family in enumerate(FAMILIES):
        for sample in range(samples):
            seed = FRAME_SEED[args.stage] + 100 * f + sample
            ids_a, ids_b, pos, neg = frame(family, sample, pool, seed, a, b)
            slot = SHAPE[family][1]
            h_a, logit_a = run(ids_a, slot)
            h_b, logit_b = run(ids_b, slot)
            p_a, p_b = logit_a.softmax(-1), logit_b.softmax(-1)
            d = h_b - h_a
            pc = (d @ v)[:, None] * v
            rest = d - pc
            # Donor: the same context with only the slot replaced by the next pair's B token.
            ids_d = ids_a.clone()
            ids_d[:, slot] = b.roll(-1)
            h_d, logit_d = run(ids_d, slot)
            other = h_d - h_a
            other = unit(other - (other @ v)[:, None] * v)
            states = dict(
                full=h_a + d,
                pc1=h_a + pc,
                rest=h_a + rest,
                flip=h_a - pc,
                rand=h_a + pc.norm(dim=1, keepdim=True) * u,
                donor=h_a + rest.norm(dim=1, keepdim=True) * other,
            )
            d_norm = d.norm(dim=1)
            ratio = pc.square().sum(1) / d.square().sum(1)
            index = t.arange(N)

            def record(name, logit, state):
                p = logit.softmax(-1)
                last = logit[:, 1]
                cols = dict(
                    lo=last[index, pos] - last[index, neg],
                    read_js_a=P.js(p_a[:, 1], p[:, 1]),
                    read_js_b=P.js(p_b[:, 1], p[:, 1]),
                    read_entropy=entropy(p[:, 1]),
                    slot_js_a=P.js(p_a[:, 0], p[:, 0]),
                    slot_js_b=P.js(p_b[:, 0], p[:, 0]),
                    d_norm=d_norm,
                    ratio_c=ratio,
                    move_norm=(state - h_a).norm(dim=1),
                    read_top=p[:, 1].argmax(-1),
                    slot_top=p[:, 0].argmax(-1),
                )
                cols = {key: x.tolist() for key, x in cols.items()}
                for k in range(N):
                    rows.append(
                        dict(
                            stage=args.stage,
                            family=family,
                            sample=sample,
                            pair=k,
                            a=pairs[k][0],
                            b=pairs[k][1],
                            recipe=name,
                            **{key: x[k] for key, x in cols.items()},
                        )
                    )
                return p

            record("A", logit_a, h_a)
            record("B", logit_b, h_b)
            record("D", logit_d, h_d)
            _, same = run(ids_a, slot, h_a)
            identity = float((same.softmax(-1) - p_a).abs().max())
            full = ""
            for name in RECIPES:
                _, logit = run(ids_a, slot, states[name])
                p = record(name, logit, states[name])
                if name == "full":
                    full = float((p[:, 1] - p_b[:, 1]).abs().max())
            exact = slot == SHAPE[family][0] - 1
            checks.append(
                dict(
                    stage=args.stage,
                    family=family,
                    sample=sample,
                    seed=seed,
                    identity_max_abs=identity,
                    full_max_abs=full if exact else "",
                    valid=int(
                        identity <= TOLERANCE and (not exact or full <= TOLERANCE)
                    ),
                )
            )
            print(
                family,
                sample,
                f"identity {identity:.1e}",
                f"full {full:.1e}" if exact else "full n/a",
                round(time.time() - start, 1),
                flush=True,
            )
    P.save(f"{args.stage}_context.csv", rows)
    P.save(f"{args.stage}_checks.csv", checks)
    meta = dict(
        stage=args.stage,
        commit=os.environ.get("LRC_COMMIT", ""),
        dirty_files=os.environ.get("LRC_DIRTY", ""),
        python=platform.python_version(),
        platform=platform.platform(),
        machine=platform.machine(),
        torch=t.__version__,
        threads=t.get_num_threads(),
        dtype=str(E.dtype),
        pairs=N,
        frames=len(FAMILIES) * samples,
        filler_pool=len(pool),
        lrc00_used_ids=len(used),
        axis_explained=axis_fraction,
        rng_matches_archive=rng_matches_archive(explore_pairs),
        seconds=round(time.time() - start, 1),
    )
    (P.out / f"{args.stage}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
