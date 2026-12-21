"""Surgical swaps in GPT-NeoX block 3. Only the final attention output is changed."""

import sys
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import heads
from heads import require

sys.path.insert(0, str(heads.HERE.parent / "lrc03i"))
import intervene as prev

SOURCES = {
    "key_k": ((0,), (1,)),
    "key_v": ((0,), (2,)),
    "key_kv": ((0,), (1, 2)),
    "spacers": ((1, 2, 3, 4), (1, 2)),
    "last_qkv": ((5,), (0, 1, 2)),
    "source_all": (tuple(range(6)), (0, 1, 2)),
}


@contextmanager
def normalize(double, full):
    """Check all six eager calls, or twelve when splitting the stem and suffix."""
    original = F.softmax
    traces = []

    def wrapped(input, dim=None, _stacklevel=3, dtype=None):
        require(
            input.dtype == torch.float64
            and input.ndim == 4
            and input.size(1) == 8
            and dim == -1
            and dtype == torch.float32,
            "unexpected softmax path",
        )
        out = original(
            input,
            dim=dim,
            _stacklevel=_stacklevel,
            dtype=torch.float64 if double else dtype,
        )
        traces.append(out.dtype)
        return out

    with patch.object(F, "softmax", wrapped):
        yield
    require(
        traces == [torch.float64 if double else torch.float32] * (6 if full else 12),
        "normalizer count",
    )


def peers(panel):
    return (10 * torch.arange(8)[:, None] + torch.tensor(heads.peer(panel))).flatten()


def read(model, ids, panel, mode, selected, reference, *, full=False):
    """A fresh reference dict is required for each batch and cache policy."""
    double = mode in ("soft64", "h_soft64")
    group = "h" + str(selected) if mode == "h_soft64" else mode
    peer = peers(panel)
    seen = set()
    n = ids.size(1) if full else 6
    layer = model.gpt_neox.layers[2]
    width = model.config.hidden_size // 8

    def check(y, who):
        if not full and y.size(0) == 4:
            require(y.size(1) == 80, "stem shape")
            return False
        require(
            y.shape[:2] == (80, n) and y.dtype == torch.float64 and who not in seen,
            "hook call",
        )
        seen.add(who)
        return True

    def qkv(module, args, y):
        if not check(y, "qkv"):
            return None
        require(panel != "near" and selected in range(8), "source panel")
        positions, which = SOURCES[group]
        states = y.view(80, n, 8, 3, width)
        out = states.clone()
        for i in positions:
            for j in which:
                out[:, n - 6 + i, selected, j] = states[
                    :, n - 6 + i, selected, j
                ].index_select(0, peer)
        return out.flatten(2)

    def mix(module, args):
        (y,) = args
        if not check(y, "mix"):
            return None
        if group == "clean":
            reference["attention"] = y.clone()
            return None
        if group in ("soft64", "terminal", "all_positions"):
            return None
        states = y.view(80, n, 8, width)
        if group in SOURCES:
            # Remove all collateral changes from the source patch, including
            # those at earlier query tokens that would affect future blocks.
            out = reference["attention"].clone().view_as(states)
            out[:, -1, selected] = states[:, -1, selected]
        else:
            out = states.clone()
            if group == "all":
                subset = range(8)
            elif group == "rest":
                require(selected in range(8), "missing head")
                subset = [i for i in range(8) if i != selected]
            else:
                require(group in heads.NAMES, "unknown group")
                subset = [heads.NAMES.index(group)]
            for i in subset:
                out[:, -1, i] = states[:, -1, i].index_select(0, peer)
        return (out.flatten(2),)

    def residual(module, args, y):
        if not check(y, "residual"):
            return None
        start = -1 if group == "terminal" else -6
        out = y.clone()
        out[:, start:] = y[:, start:].index_select(0, peer)
        return out

    expected = {"mix"}
    handles = [layer.attention.dense.register_forward_pre_hook(mix)]
    if group in SOURCES:
        expected.add("qkv")
        handles.append(layer.attention.query_key_value.register_forward_hook(qkv))
    if group in ("terminal", "all_positions"):
        expected.add("residual")
        handles.append(layer.register_forward_hook(residual))
    try:
        with normalize(double, full):
            z = prev.read(model, ids, tail=6, full=full)
    finally:
        for h in handles:
            h.remove()
    require(seen == expected, "hook coverage")
    return z
