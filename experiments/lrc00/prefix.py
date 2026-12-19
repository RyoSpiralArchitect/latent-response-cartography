"""Prefix checks. Keep identical query inputs across contexts."""

import sys
from pathlib import Path
import torch as t
from torch.nn.functional import normalize as unit

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot as P

m = P.model(143000)
net = m.gpt_neox
E = net.embed_in.weight
R = E[2:50277].norm(dim=1).median()
states = []
for layer in net.layers:
    layer.register_forward_hook(lambda m, a, y: states.append(y[:, -1].clone()))
rows = []
idx = t.randperm(50275, generator=t.Generator().manual_seed(7788))[:32] + 2
for batch in range(4):
    x = (
        unit(t.randn(64, 512, generator=t.Generator().manual_seed(20261218 + batch)))
        * R
    )
    tests = [
        ("solo", None),
        ("bos", E[0]),
        ("zero", t.zeros_like(x)),
        ("repeat", x),
        (
            "random_fixed",
            unit(t.randn(1, 512, generator=t.Generator().manual_seed(333 + batch)))[0]
            * R,
        ),
    ]
    tests.extend(("token", E[i]) for i in idx)
    for k, (cond, first) in enumerate(tests):
        for gap in [1] if first is None else [1, 0]:
            states.clear()
            seq, mask, pos = x[:, None], None, [0]
            if first is not None:
                seq = t.stack((first.expand_as(x), x), 1)
                pos = [0, gap]
                mask = (
                    t.tensor([[0.0, -t.inf], [0.0, 0.0]])
                    .view(1, 1, 2, 2)
                    .expand(64, 1, 2, 2)
                )
            net(
                inputs_embeds=seq,
                position_ids=t.tensor([pos]),
                attention_mask=mask,
                use_cache=False,
            )
            for j, h in enumerate(states):
                rows.append(
                    dict(
                        batch=batch,
                        cond=cond,
                        token=int(idx[k - 5]) if cond == "token" else "",
                        gap=gap if first is not None else "",
                        layer=j + 1,
                        **P.geom(h),
                    )
                )
P.save("prefix.csv", rows)
