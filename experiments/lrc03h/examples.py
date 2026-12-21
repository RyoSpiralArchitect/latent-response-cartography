"""Print two concrete quartets from the matched panel. Tokenizer is optional."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factorial
from heads import matched, require, base


def read_examples():
    table = factorial.collect(matched.HERE / "data", ("clean",))[4, "clean"]
    cases = list(factorial.blocks(table))
    plan = matched.manifest()
    for sign in (True, False):
        idx, cols, obs = next(
            (key, rows, r)
            for key, rows, r in cases
            if r["unchanged"]
            and ((r["interaction"] > 0) if sign else (r["interaction"] < 0))
        )
        expected = (0, "draw", 0, 0) if sign else (1, "draw", 0, 1)
        require(idx == expected, "illustration order")
        frame = plan["frames"][idx[0]]
        yield idx, frame, cols, obs


def display(tokenizer=None):
    if tokenizer is not None:
        from tokenizers import Tokenizer

        require(base.digest(tokenizer) == base.TOKENIZER, "tokenizer")
        tok = Tokenizer.from_file(str(tokenizer))
    for idx, f, cols, obs in read_examples():
        print("Frame, order, group, fixed state", idx)
        print("Keys", f["keys"][:4], "X,Y", f["pair"], "P,Q", f["fragment"])
        print("State, D, log odds for abcd at P then Q, leaders in the same order")
        for i, col in enumerate(cols):
            pairs = [col[t, k] for t in "pq" for k in "abcd"]
            print(
                i,
                format(obs["D" + str(i)], "+.8f"),
                " ".join(format(lo, "+.6f") for lo, t in pairs),
                [t for lo, t in pairs],
            )
        print("Interaction", obs["interaction"])
        if tokenizer is not None:
            print("Keys", [tok.decode([x]) for x in f["keys"][:4]])
            print("Spacers", tok.decode(f["spacers"][-4:]))
            for tag, end in zip("pq", f["fragment"], strict=True):
                for answer in (*f["pair"], cols[0][tag, "a"][1]):
                    char = tok.decode([end, answer])
                    require(tok.encode(char).ids == [end, answer], "rendering")
                    print(tag, answer, char, char.encode("utf-8").hex())


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--tokenizer", type=Path)
    display(cli.parse_args().tokenizer)
