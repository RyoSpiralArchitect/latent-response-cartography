"""Audit the sealed attempt and the separate numerical diagnosis. No response inference."""

from pathlib import Path
import json
import math
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plan_c import BASE, q, require
from plan import ev
from stopped import check as stop

NUM = BASE / "numerics"
PROBE_PLAN = "5af9a3de25aa9fc2a40577a56d03ae26dabf71c8"
PROBE = "dd3e3c8b16137eb2b94a72beb3aea405343b493e"
PROBE_TREE = "223c2938abdd5970eb0e9a2af4da9bcc643b900e"
STOPPED = "2026-12-31T13:28:05+00:00"


def check_attempt():
    stop.check()
    loc = BASE / "stopped"
    require(
        ev.sha(loc / "start.json")
        == "2dad6978b1fe1eaa76d607d4abf832734f7209074edfa92292ac3847b75fa6d5",
        "first receipt",
    )
    first = json.loads((loc / "start.json").read_bytes())
    ref = json.loads(ev.REFERENCE.read_bytes())
    fixed = json.loads((BASE / "inputs.json").read_bytes())
    require(
        all(first[k] == v for k, v in fixed.items())
        and all(first[k] == ref[k] for k in (*ev.PINNED, "radius")),
        "08B input or lock",
    )
    require(
        (loc / "progress.txt").read_text().splitlines()[-1]
        == "Thu Dec 31 13:28:05 UTC 2026"
        and ev.stamp(first["started_utc"]) < ev.stamp(STOPPED),
        "stop time",
    )
    return first


def matched(rec):
    return 0 <= rec["max_abs"] <= 1e-8 and rec["same_binary"] and rec["same_top"]


def check_stages(probe):
    for what in ("layers", "double_layers"):
        layers = probe[what]
        require(len(layers) == 6, "layers")
        for stage in layers:
            require(
                all(math.isfinite(x) and x >= 0 for x in stage.values()),
                "finite layer statistics",
            )
            require(
                (stage["probability_changes"] == 0) == (stage["post_softmax"] == 0),
                "first nonzero change",
            )
    layers = probe["layers"]
    j = next((k for k, v in enumerate(layers) if v["probability_changes"]), None)
    require(probe["first_difference"] == j, "first probability mismatch")
    if probe["path"] == "ray":
        require(
            (probe["trial"], probe["left"], j) == (9744, 1569, 4),
            "offending coordinate",
        )
        require(
            probe["legacy"]["max_abs"] == stop.ERROR
            and probe["legacy"]["same_binary"]
            and probe["legacy"]["same_top"],
            "stopping difference",
        )
        v = layers[j]
        require(
            v["cast_changes"] == v["probability_changes"] == 1
            and v["pre_softmax"] <= 1e-8
            and all(x["cast_changes"] == 0 for x in layers[:j]),
            "rounded term",
        )
        require(
            set(probe["swaps"]) == {"cache_to_full", "full_to_cache"}
            and all(matched(x) for x in probe["swaps"].values()),
            "two directed swaps",
        )
    else:
        require(
            matched(probe["legacy"]) and probe["swaps"] is None, "control coordinate"
        )
    require(
        probe["inputs"] == 24 + 8 * int(probe["swaps"] is not None), "forward counts"
    )
    require(
        matched(probe["double"]) and probe["probe_error"] == 0,
        "probe effect or double attention drift",
    )
    for mode in ("full", "cache"):
        diff = probe["precision_shift"][mode]
        require(
            diff["same_binary"] and diff["same_top"] == (probe["path"] == "ray"),
            "precision comparison",
        )


def check_numerics(first):
    require(
        ev.sha(NUM / "start.json")
        == "94c12b1bc159e203f36326acc431a9c6ec243de5b0b05fce701aea09dff03aa8"
        and ev.sha(NUM / "run.json")
        == "d47b66422dad006a45a0a8305eb3ae17926f58703ff7c06ff4831debc1b01840",
        "diagnostic receipts",
    )
    start = json.loads((NUM / "start.json").read_bytes())
    hashes = json.loads((NUM / "run.json").read_bytes())["sha256"]
    vectors = json.loads((BASE / "vectors.json").read_bytes())
    names = "AB CD arc ray turn aim sham".split()
    info = dict(
        alternate_softmax="float64",
        protocol=PROBE_PLAN,
        frame=list(stop.FRAME),
        seed=q.SEED,
        inputs_sha256=first["inputs_sha256"],
        budget=9960,
        probes=7,
        refinements=583,
        vectors_sha256=first["vectors_sha256"],
        vector_sha256=vectors["vector_sha256"],
        geometry=vectors["geometry"],
    )
    rec = ev.metadata(
        NUM, "LRC-08B-N", PROBE, PROBE_TREE, [p + ".json" for p in names], info, hashes
    )
    require(all(rec[k] == v for k, v in start.items()), "diagnostic start")
    _, items, _, _ = q.manifest()
    group = items[stop.FRAME]
    base = sum(
        len(lab.ticks(path)) for lab in group for path in q.PATHS if path != "split"
    )
    require(base == 2788 and rec["refinements"] <= 2048, "diagnostic grid")
    prompts = 2 * (base + rec["refinements"])
    peak = 0.0
    for p in names:
        part = json.loads((NUM / (p + ".json")).read_bytes())
        require(
            part["path"] == p
            and 0 <= part["left"] < q.LIMIT
            and 0 <= part["cell"] < 4
            and part["trial"] == group[part["cell"]].trial,
            "probe identity",
        )
        check_stages(part)
        prompts += part["inputs"]
        peak = max(peak, part["double"]["max_abs"])
    require(
        prompts == rec["total_prompts"] == 6918 <= rec["budget"]
        and rec["checks"] == dict(reproduced=True, rounded=True, double_agrees=True),
        "numerical decisions",
    )
    print(
        "LRC-08B-N", prompts, "inputs,", len(names), "brackets, peak double error", peak
    )
    return rec


def check():
    first = check_attempt()
    return first, check_numerics(first)


if __name__ == "__main__":
    check()
