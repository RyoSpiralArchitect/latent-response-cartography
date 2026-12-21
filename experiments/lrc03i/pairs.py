"""Fixed query pairs and position partitions in LRC-03 and LRC-03B."""

import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lrc03b"))
import spans
from spans import gap, base, require

HERE = Path(__file__).resolve().parent
SEED = 2026122223
LAYERS = tuple(range(1, 6))
PANELS = ("fragment", "ascii", "pair1", "pair4")
PROMPTS = 42240
CONTROL = 7040
ROWS = PROMPTS * len(LAYERS)
INPUTS = "c181734f30db6a03fe731ba24200e661ba05bf3d478d17ebdd9761892715f014"
PEERS = (1, 0, 6, 7, 8, 9, 2, 3, 4, 5)
POS = ("K", "G", "T")
PARTS = ("G1", "G2", "G3", "G4")
STATES = ("clean", *POS)
HEADER = (
    *base.COLUMNS[:6],
    "panel",
    "block",
    *(name + "_" + field for name in STATES for field in ("lo", "top")),
    "G_js",
    *(name + "_lo" for name in PARTS),
)


def select(kind, tag):
    task, mode, probe, first, _ = tag.split("_")
    if task == "opposed":
        if kind in ("tail_fragment", "tail_ascii"):
            if mode == "fresh":
                return kind.split("_")[1]
            if mode == "adjacent" and probe == "0" and first == "p":
                return "before"
        if kind == "pair_fragment" and probe == "mixed" and mode in ("1x1", "4x4"):
            return "pair" + mode[0]
    return None


def partition(panel):
    key, tail = {
        "before": (1, 3),
        "fragment": (0, 3),
        "ascii": (0, 3),
        "pair1": (3, 6),
        "pair4": (0, 6),
    }[panel]
    return {
        "K": (key,),
        "G": tuple(i for i in range(tail - 1) if i != key),
        "T": (tail - 1,),
    }


def batches(a, b):
    for layouts in (gap.batches(a), spans.batches(b)):
        for x, y, rows in layouts:
            _, kind, tag = rows[0][0][:3]
            panel = select(kind, tag)
            if panel:
                yield panel, x, y, rows


def validate(panel, rows):
    pos = partition(panel)
    length = pos["T"][0] + 1
    require(len(rows) == 80, "batch length")
    k, kind, arm = rows[0][0][:3]
    for i, (key, seq) in enumerate(rows):
        z, u = divmod(i, 10)
        m, o = base.CELLS[z % 4]
        expected = (k, kind, arm[:-1] + "pq"[z // 4], m, o, base.QUERIES[u])
        require(key == expected and select(kind, key[2]) == panel, "batch order")
        alt = rows[10 * z + PEERS[u]][1]
        q = len(seq) - length + pos["K"][0]
        require(
            seq[:q] == alt[:q] and seq[q] != alt[q] and seq[q + 1 :] == alt[q + 1 :],
            "key-only pair",
        )


def coverage(a, b):
    h = hashlib.sha256()
    counts = dict.fromkeys((*PANELS, "before"), 0)
    for panel, _, _, rows in batches(a, b):
        validate(panel, rows)
        base.inputs_hash(rows, h)
        counts[panel] += len(rows)
    require(
        counts
        == dict(fragment=14080, ascii=14080, pair1=7040, pair4=7040, before=7040),
        "sample",
    )
    return h.hexdigest()


if __name__ == "__main__":
    print(coverage(gap.manifest(), spans.manifest()))
