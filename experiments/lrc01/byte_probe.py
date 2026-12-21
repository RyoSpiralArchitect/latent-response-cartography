"""Exploratory LRC-01X: prefix sensitivity and isolated tokenizer round trips."""

import argparse
import hashlib
import json
import os
import sys
from itertools import groupby
from pathlib import Path

import torch
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "lrc00")]
from archive import write

TOKEN_HASH = "c24618a1b3e6a38167beff1c72cffd126c3a66254347304b50547d12c5f25624"
HEADS = ["Sample.", "A label:", "2026", "Reply", "Data", "ABC", "日本語", "Test 8"]


def run(weights, tokenizer, out):
    if hashlib.sha256(tokenizer.read_bytes()).hexdigest() != TOKEN_HASH:
        raise ValueError("tokenizer")
    tok = Tokenizer.from_file(str(tokenizer))
    plan = []
    for i, head in enumerate(HEADS):
        start = tok.encode(head + "\n").ids
        for char in ["X", "A", "!", "ぁ", "丁", "Á"]:
            seq = tok.encode(head + "\n" + char).ids
            incomplete = char in "ぁ丁Á"
            if incomplete and seq[-1] != 212:
                raise ValueError(seq)
            prompt = seq[:-1] if incomplete else seq
            if prompt[:-1] != start:
                raise ValueError(prompt)
            plan.append((i, char, incomplete, prompt))
    out.mkdir(parents=True, exist_ok=False)
    out = out.resolve()
    (out / "143000.safetensors").symlink_to(weights.resolve())
    (out / "hashes.txt").write_bytes((HERE.parent / "lrc00/hashes.txt").read_bytes())
    os.chdir(out)
    import pilot

    m = pilot.model(143000).double()
    rows = []
    for _, group in groupby(plan, key=lambda p: len(p[-1])):
        batch = list(group)
        ids = torch.tensor([p[-1] for p in batch])
        lp = m(input_ids=ids, use_cache=False).logits[:, -1].log_softmax(-1)
        for (i, char, incomplete, prompt), z in zip(batch, lp):
            rows.append(
                dict(
                    head=i,
                    char=char,
                    incomplete=int(incomplete),
                    last=prompt[-1],
                    ids=" ".join(map(str, prompt)),
                    logp212=float(z[212]),
                    logp25967=float(z[25967]),
                    lo=float(z[212] - z[25967]),
                    rank212=int((z > z[212]).sum()) + 1,
                )
            )
    write(out / "prefix.csv", rows)
    ids = [212, 96, 12849, 38679, 33640, 25967]
    records = [
        dict(
            id=i,
            representation=tok.id_to_token(i),
            decoded=tok.decode([i]),
            reencoded=tok.encode(tok.decode([i])).ids,
        )
        for i in ids
    ]
    (out / "tokens.json").write_text(
        json.dumps(records, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["weights", "tokenizer", "out"]:
        p.add_argument(name, type=Path)
    run(**vars(p.parse_args()))
