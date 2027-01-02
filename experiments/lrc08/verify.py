"""Rebuild LRC-08 from raw pairs, including the 07d overlap and independent audit."""

import argparse
import itertools
import json
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plan08 as a
from plan08 import old, require
import audit08
import flips08
import evidence06 as ev
import score08 as score
import secondary08 as extra

INPUTS = "b2d928a7ff2fe949e5bb9c5cb4c371bc629f0bd1"
RUN = "3b97e206ebeb6699540b471830029439063a474d"
TREE = "d9da86aaa6f2cbea276123d031ea8ec73169ad8f"
AUDIT = "cb7773ee3ad0c50a278b1b87eff62c1d815f5114"
PREDICTED = "89f0cca0107ecc9db5fd0b4b80b9668ac17b6582"
RESULT = "8173b1eb553a3da13d5326967d7107140ddd9842"
HASHES = {
    "labels.csv": "6f8a9e6ef0a6b823cfcfbe4f631c9640f9e2fb8faf41a3e042901c53ad1d35d4",
    "output.csv": "a32a6bdfed55f9b60af7c5b9abac8e860106cc4a192efabead248ebd9edb4580",
}
PREDICTIONS = "3f7529e3481df9a9a3ab00b7b45ad613997aa1b771abe9fac75e4c81ee28c5fe"

PRIOR = """../lrc00/pilot.py ../lrc00/hashes.txt ../lrc00b/requirements.lock
../lrc02/measure.py ../lrc02/panel.py ../lrc03/acquire.py ../lrc03/gap.py
../lrc04/prior04.py ../lrc04/layout04.py ../lrc05/data/run.json ../lrc05/frames.json
../lrc05/plan05.py ../lrc05/schema05.py ../lrc05/circuit05.py ../lrc05/data/panel_A.csv.gz ../lrc05/data/panel_B.csv.gz
../lrc06/design06.py ../lrc06/model06.py ../lrc06/measure06.py ../lrc06/smoke06.py ../lrc06/evidence06.py
../lrc06/panel06.py ../lrc06/frames.json ../lrc06/read06.py ../lrc06/stats06.py ../lrc06/rotation/measure_rot.py
../lrc06/rotation/estimate_rot.py ../lrc06/rotation/plan_rot.py ../lrc06/transfer/data/new/estimates.csv
../lrc07/evidence.sha256 ../lrc07/decode07.py ../lrc07/audit07.py ../lrc07/measure07.py
../lrc07/plan07.py ../lrc07/score07.py ../lrc07/frames.json ../lrc07/words/inventory.json
../lrc07/words/plan_words.py ../lrc07/words/select_words.py ../lrc07/words/score_words.py
../lrc07/projection/prepared/pool.json ../lrc07/reuse/plan_reuse.py ../lrc07/reuse/score_reuse.py
../lrc07/reuse/measure_reuse.py ../lrc07/reuse/data/run.json ../lrc07/reuse/data/labels.csv
../lrc07/reuse/data/output.csv.gz ../lrc07/reuse/audit/cases.json ../lrc07/reuse/audit/source.csv
../lrc07/reuse/audit/surfaces.json""".split()
FROZEN = "protocol.md inputs.json plan08.py measure08.py smoke08.py vectors.json effects08.py score08.py test08.py".split()
SECONDARY = "audit08.py secondary.md secondary08.py test_secondary.py".split()
RAW = ["run.json", "labels.csv", "output.csv.gz", "predictions.csv.gz"]


def metadata():
    vectors = json.loads((HERE / "vectors.json").read_bytes())
    inputs = json.loads(a.INVENTORY.read_bytes())
    require(
        vectors["source_vectors"] == old.GEOMETRY == inputs["source_vectors"],
        "geometry source",
    )
    # begin() stored the list of settings. finish() uses the same key for the
    # maximum placement error. Retain both original receipts and check the change.
    start = json.loads((a.DATA / "start.json").read_bytes())
    require(
        ev.sha(a.DATA / "start.json")
        == "c4e8fc5839b0cce8b8ab4ba1eac09f06bd3f528f1c2f366ef8304a4c8dfd9fd1",
        "start receipt",
    )
    require(all(start[k] == value for k, value in inputs.items()), "original settings")
    fields = dict(
        inputs,
        geometry_file_sha256=ev.sha(HERE / "vectors.json"),
        inventory_sha256=ev.sha(a.INVENTORY),
        geometry=vectors["geometry"],
        vector_sha256=vectors["vector_sha256"],
        radius=vectors["radius"],
    )
    receipt = ev.metadata(a.DATA, "LRC-08", RUN, TREE, a.RAW, fields, HASHES)
    completion = {"direct", "sha256", "vector_sha256", "ended_utc"}
    require(
        receipt.keys() == start.keys() | completion
        and all(receipt[k] == v for k, v in start.items() if k != "geometry"),
        "receipt mismatch",
    )
    expected = [
        [i, f, style, arm, k]
        for i, f in old.a.DIRECT
        for style, arm, k in itertools.product(a.STYLES, a.ARMS, a.METHODS)
    ]
    ev.check_direct(receipt, expected)
    require(
        len(receipt["direct"]) == 48 and receipt["direct_prompts"] == 1728,
        "direct input count",
    )
    require(
        old.read06.digest(a.DATA, "predictions.csv") == PREDICTIONS
        and not (a.DATA / "predictions.csv").exists(),
        "frozen decisions",
    )
    return receipt


def history(rec):
    sequence = [a.PARENT, a.PROTOCOL, INPUTS, RUN, AUDIT, PREDICTED, RESULT]
    ev.history(sequence, [(rec, [HERE / x for x in FROZEN + PRIOR])])
    require(
        ev.authored(RUN)
        < ev.stamp(rec["started_utc"])
        < ev.authored(AUDIT)
        < ev.stamp(rec["ended_utc"])
        < ev.authored(PREDICTED)
        < ev.authored(RESULT),
        "execution order",
    )
    for sha, names in (
        (a.PROTOCOL, ["protocol.md"]),
        (INPUTS, ["plan08.py", "measure08.py", "smoke08.py", "inputs.json"]),
        (AUDIT, SECONDARY),
        (PREDICTED, ["data/" + x for x in RAW]),
        (RESULT, ["data/" + x for x in (*score.TABLES, *extra.FILES)]),
    ):
        for name in names:
            require(
                ev.git("cat-file", "blob", sha + ":experiments/lrc08/" + name)
                == (HERE / name).read_bytes(),
                "version of " + name,
            )
    require(
        set(
            ev.git("ls-tree", "--name-only", PREDICTED + ":experiments/lrc08/data")
            .decode()
            .splitlines()
        )
        == set(RAW),
        "only predictions and raw data in prediction commit",
    )
    for sha in (RUN, AUDIT):
        require(
            not ev.git("ls-tree", sha, "experiments/lrc08/data"),
            "unexpected results before run completion",
        )


def regenerate():
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        score.previous.predict(a.DATA, tmp / "predictions.csv")
        require(ev.sha(tmp / "predictions.csv") == PREDICTIONS, "blind predictions")
        verdict = score.calculate(a.DATA, tmp, tmp)
        ev.same(a.DATA, tmp, score.TABLES)
        independent = audit08.recount(a.DATA)
        error = audit08.compare(a.DATA, independent)
        extra.generate(a.DATA, tmp, independent)
        ev.same(a.DATA, tmp, extra.FILES)
        flips08.generate(a.DATA, tmp)
        ev.same(a.DATA, tmp, ["changes.csv"])
        return verdict, error


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--history",
        action="store_true",
        help="Also check the full original Git history",
    )
    args = cli.parse_args()
    ev.check_inventory(HERE, PRIOR)
    receipt = metadata()
    if args.history:
        history(receipt)
        print("Verified plan, execution, supplement, prediction and scoring revisions.")
    result, error = regenerate()
    print("LRC-08", result["larger"], result["gates"])
    print("07d replay", result["overlap_07d"])
    print("Evidence and output tables agree. Independent interval error", error)
