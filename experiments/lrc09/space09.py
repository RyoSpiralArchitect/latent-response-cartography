"""Input-only closeness between vocabulary words. Reads one tensor and never runs a model."""

import json

import numpy as np

VOCAB = range(2, 50277)
DIRECTIONS, FIRST = 30, 8


def embedding(path):
    """Read the input embedding table out of a safetensors checkpoint."""
    with open(path, "rb") as fp:
        size = int.from_bytes(fp.read(8), "little")
        item = json.loads(fp.read(size))["gpt_neox.embed_in.weight"]
        start, end = item["data_offsets"]
        fp.seek(8 + size + start)
        raw = fp.read(end - start)
    kind = {"F16": "<f2", "F32": "<f4"}[item["dtype"]]
    return np.frombuffer(raw, kind).reshape(item["shape"]).astype(float)


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


class Space:
    """Unit embeddings, and the same words seen in the strongest directions of the vocabulary."""

    def __init__(self, path):
        self.words = unit(embedding(path))
        x = self.words[VOCAB.start : VOCAB.stop]
        self.center = x.mean(0)
        _, axes = np.linalg.eigh((x - self.center).T @ (x - self.center))
        self.axes = axes[:, ::-1]

    def strong(self, ids, n=DIRECTIONS):
        return (self.words[ids] - self.center) @ self.axes[:, :n]

    def closeness(self, ids):
        """Cosine in the table, within the 30 strongest directions and within the first 8 of them. Word by word."""
        views = self.words[ids], unit(self.strong(ids)), unit(self.strong(ids, FIRST))
        return tuple(x @ x.T for x in views)

    def products(self, ids):
        """What a map read from the table may use of two words. One row per pair i < j.

        The products of their places in the strongest directions, both ways round, their cosine and a constant.
        """
        x = self.strong(ids)
        x = x - x.mean(0)
        x = x / np.sqrt((x**2).mean())
        i, j = np.triu_indices(len(ids), 1)
        p, q = np.triu_indices(DIRECTIONS)
        both = x[i][:, p] * x[j][:, q] + x[i][:, q] * x[j][:, p]
        cosine = (self.words[ids] @ self.words[ids].T)[i, j]
        return np.column_stack([both, cosine, np.ones(len(i))])

    def to_keys(self, ids, keys):
        """The first two of these cosines from every word to one key per list. Rows: keys. Columns: words."""
        full = self.words[keys] @ self.words[ids].T
        return np.stack(
            [full, unit(self.strong(keys)) @ unit(self.strong(ids)).T], axis=-1
        )
