"""LRC-01P. One invocation per panel. Requires the package lock of LRC-00-B."""

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
from itertools import product
from pathlib import Path

import torch
from torch.nn.functional import normalize

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lrc00")]
from design import generate, panels, prefix

HASH = "e0ed48a58a79d3a2997bf520690380c9074ff7f2ca20cbd349da9870b90cf23c"


def require(ok, label):
    if not ok:
        raise ValueError(label)


def run(weights, out):
    path = HERE / "panel.json"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == HASH, "panel digest")
    plan = json.loads(path.read_text())
    require(plan == generate(), "panel ID drift")
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
    ).strip()
    require(
        not subprocess.check_output(
            ["git", "status", "--porcelain", "--", ".", "../lrc00", "../lrc00b"],
            cwd=HERE,
        ),
        "dirty source",
    )
    out.mkdir(parents=True, exist_ok=False)
    weights = weights.resolve()
    (out / "143000.safetensors").symlink_to(weights)
    (out / "hashes.txt").write_bytes((HERE.parent / "lrc00/hashes.txt").read_bytes())
    os.chdir(out)
    import pilot

    torch.set_num_threads(4)
    m = pilot.model(143000).double()
    net = m.gpt_neox
    E = net.embed_in.weight
    R = E[2:50277].norm(dim=1).median()
    cache = {}

    def hook(mod, args, y):
        cache["h"] = y[:, -1].clone()
        if cache["patch"] is not None:
            y = y.clone()
            y[:, -1] = cache["patch"]
            return y

    net.layers[2].register_forward_hook(hook)

    def forward(ids=None, patch=None, embeds=None):
        cache["patch"] = patch
        h = net(input_ids=ids, inputs_embeds=embeds, use_cache=False).last_hidden_state
        return cache["h"], m.embed_out(h[:, -1])

    fit = (
        normalize(
            torch.randn(64, 512, generator=torch.Generator().manual_seed(20261218))
        ).double()
        * R
    )
    train, _ = forward(embeds=fit[:, None])
    _, s, V = torch.linalg.svd(train - train.mean(0), full_matrices=False)
    v = V[0]
    fraction = float(s[0] ** 2 / (s @ s))
    require(abs(fraction - 0.9422928629569538) < 1e-6, "axis mismatch")
    blocks = list(panels(plan))
    rows = []
    errors = []
    for start in range(0, len(blocks), 16):
        group = blocks[start : start + 16]
        for mapping, order in [(0, 0), *product([1, -1], repeat=2)]:
            seq = [
                prefix(r, mapping, order) + [t]
                for _, _, r in group
                for t in (r["a"], r["b"], *r["d"])
            ]
            ids = torch.tensor(seq)
            h, l = forward(ids)
            labs = ["a", "b"] + [f"d{i}" for i in range(8)]
            logits = l.reshape(len(group), 10, -1)
            ratio = [None] * len(group)
            if mapping:
                ha, hb = h[::10], h[1::10]
                delta = hb - ha
                pc = (delta @ v)[:, None] * v
                ratio = (pc.square().sum(1) / delta.square().sum(1)).tolist()
                _, p = forward(
                    ids[::10].repeat(4, 1), torch.cat([ha, hb, ha + pc, hb - pc])
                )
                p = p.reshape(4, len(group), -1).transpose(0, 1)
                err = float(
                    (p[:, :2].softmax(-1) - logits[:, :2].softmax(-1)).abs().max()
                )
                require(err <= 1e-9, "identity/full check")
                errors.append(err)
                logits = torch.cat([logits, p[:, 2:]], 1)
                labs += ["pc1", "rest"]
            lp = logits.log_softmax(-1)
            require(torch.isfinite(lp).all(), "nonfinite logits")
            for i, (tag, k, r) in enumerate(group):
                x, y = r["x"], r["y"]
                for j, lab in enumerate(labs):
                    z = logits[i, j]
                    top = z.topk(2)
                    rows.append(
                        dict(
                            panel=tag,
                            block=k,
                            m=mapping,
                            o=order,
                            query=lab,
                            lo=float(z[x] - z[y]),
                            logpx=float(lp[i, j, x]),
                            logpy=float(lp[i, j, y]),
                            rankx=1 + int((z > z[x]).sum()),
                            ranky=1 + int((z > z[y]).sum()),
                            top=int(top.indices[0])
                            if top.values[0] > top.values[1]
                            else -1,
                            pc_share=ratio[i],
                        )
                    )
        print(start + len(group), len(rows), flush=True)
    require(len(rows) == 208 * 58, "incomplete run")
    with open("readouts.csv", "x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    meta = dict(
        local_head=head,
        tree=subprocess.check_output(
            ["git", "rev-parse", "HEAD^{tree}"], cwd=HERE, text=True
        ).strip(),
        rows=len(rows),
        panel_sha256=HASH,
        model_sha256=hashlib.sha256(weights.read_bytes()).hexdigest(),
        readouts_sha256=hashlib.sha256(Path("readouts.csv").read_bytes()).hexdigest(),
        python=platform.python_version(),
        platform=platform.platform(),
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        dtype=str(E.dtype),
        axis_fraction=fraction,
        max_check=max(errors),
    )
    Path("run.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("weights", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    run(args.weights, args.out.resolve())
