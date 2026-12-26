"""Replay all LRC-07 actions, controls and decisions without the model or dependencies."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "words"))
import plan07 as a
import decode07
import score07
import contrast07
import audit07
import outer07

sys.path.insert(0, str(HERE / "projection"))
import plan_projection as c

sys.path.insert(0, str(HERE / "reuse"))
import plan_reuse as d
import score_reuse as sd
import source_groups as groups_d
import trace_reuse as trace
import score_projection as sc
import revisit07
from plan07 import require
import evidence06 as ev
import plan_words as w
import example_words as example
import select_words as sel
import score_words as score

ALT = HERE / "marked"
RAW = HERE / "data"
WORD = w.HERE / "data"
EXTRA = """../lrc00/pilot.py ../lrc00/hashes.txt ../lrc00b/requirements.lock
../lrc02/measure.py ../lrc02/panel.py ../lrc03/acquire.py ../lrc03/gap.py
../lrc04/prior04.py ../lrc04/layout04.py ../lrc05/data/run.json ../lrc05/frames.json
../lrc05/plan05.py ../lrc05/schema05.py ../lrc05/circuit05.py ../lrc05/data/panel_A.csv.gz ../lrc05/data/panel_B.csv.gz
../lrc06/transfer/vocab.json ../lrc06/evidence.sha256 ../lrc06/design06.py ../lrc06/model06.py ../lrc06/measure06.py ../lrc06/smoke06.py
../lrc06/evidence06.py ../lrc06/frames.json ../lrc06/panel06.py ../lrc06/stats06.py ../lrc06/read06.py ../lrc06/audit06.py
../lrc06/score06.py ../lrc06/analyze06.py ../lrc06/rotation/measure_rot.py ../lrc06/rotation/plan_rot.py
../lrc06/rotation/estimate_rot.py ../lrc06/rotation/score_rot.py ../lrc06/rotation/data/estimates.csv ../lrc06/transfer/data/paired/estimates.csv
../lrc06/rotation/frames.json ../lrc06/rotation/data/targets.csv ../lrc06/transfer/data/new/estimates.csv ../lrc06/transfer/data/new/targets.csv ../lrc06/transfer/data/new/run.json ../lrc06/transfer/data/new/pairs.csv.gz ../lrc06/transfer/data/new/solo.csv""".split()
PLAN_A = "08f26f52332f4fddd544a374f6b86636d5513eef"
RUN_A = "6c59029dcea58fb0e54dc4cd6e1f0e3af649f948"
TREE_A = "45437303e6ff5a982d7757c1c48b7b5dc61b8f1d"
BLIND = "3d04b1d3c5e5a2f1999610bbf13e47a550626e40"
PLAN_B = "671bac217f2c70d05d909fd25908799581c458be"
EXPERIMENTS = [
    [
        "903587e534e9b0955708f18973634d77fd1785be",
        "84fd8a86994ae8faed5aa259dd6df16d011ba20f",
        {
            "solo.csv": "4f6aa629bde707b383ecfb2fb789d1fadfa49e93dca53cc3d8a19c2fe45ffa9e",
            "support.csv": "b9ab7ca724592733184d8923c2fcff490880c974ea90811c975542515a3b8a54",
            "test.csv": "11561ecc4e81565b902fb75546ef06f2f6b99266d896ed1b98899e63c09d6883",
        },
    ],
    [
        "08566ce0bda9bc5f1e804e8f071f3511442929b0",
        "3c0cfac43e1fe3af78025da609670a1c88bdb656",
        {
            "solo.csv": "f7e83e6b2dd4272f01a094fe9d2d339d1630e6844d21c9060b813335f48d1faa",
            "support.csv": "28c73081fcc8bb3966b085c0f62c70bc82b5a9e4fff3a93ce3d7a82932a7b7e8",
        },
    ],
    [
        "82c85ddfc44c8ce6054394e701de5b52acf93d85",
        "7af7f899c03beeda01f07531a680bbf8a2e56c3c",
        {
            "test.csv": "47e09bba67c659d66e4322f61ee267d51e0a6a4c3e81163e5e4bf969fa6289c7"
        },
    ],
]
HASH_A = {
    "actions.csv": "ac09f7e56cbf2ab272946974df193e4e69b57c505124c45c296398380eafb0cd",
    "labels.csv": "b72e1506e9f3f31316ef57831f54e6f9cff0c1ae131d62929bab8fb706a18dea",
    "output.csv": "b0a8ef02d7b125eacb6e47c65d5f90232fe60daff056781a2f4e9f08462f4b00",
}
HASH_M = {
    "actions.csv": "ac09f7e56cbf2ab272946974df193e4e69b57c505124c45c296398380eafb0cd",
    "labels.csv": "b72e1506e9f3f31316ef57831f54e6f9cff0c1ae131d62929bab8fb706a18dea",
    "output.csv": "7ac2e0b50ea1ce52134e032c443ac23ab8b36d4c8d0037312d9fc8a9c7c0765f",
}
A_FILES = "plan07.py protocol.md frames.json marked.json revisit07.py prior.csv".split()
A_SOURCE = (
    A_FILES
    + "contrast07.py decode07.py measure07.py score07.py test07.py smoke07.py".split()
)
B_FILES = ["words/" + k for k in ("plan_words.py", "inventory.json", "protocol.md")]
B_SOURCE = B_FILES + [
    "words/" + k
    for k in (
        "measure_words.py",
        "example_words.py",
        "select_words.py",
        "score_words.py",
        "test_words.py",
        "smoke_words.py",
    )
]


C_SOURCE = B_SOURCE + [
    "projection/" + k
    for k in (
        "protocol.md",
        "plan_projection.py",
        "prepare_projection.py",
        "measure_projection.py",
        "score_projection.py",
        "smoke_projection.py",
        "test_projection.py",
    )
]
EXPERIMENTS_C = [
    [
        "53a7624c0b94400de2780e6258d1fd7ef5fb1cd4",
        "387c92bfdf8c3ab223261a7ef1bac1e46e4e5973",
        {
            "pool.json": "db7ffdc6c0dcf31eae185050897226580958aac18d6e363b9e4765cd745b9bc5",
            "queries.csv": "b42ac24441d316e0321f6f0a4b303e45f19f1d434090805924f9cfd5d379e769",
            "scores.csv": "309d02f0c3df838ba3dbd1a0c1dfcf45b26ac25e23d5af755e8f7465af5d7e96",
        },
    ],
    [
        "c47839e709161fdd043c164f24b79acdc30c90c3",
        "8114b681e39d59d86b3657c1b141f44dae3098c4",
        {
            "neighbor.csv": "d34f74cd14c30d9d2dcf32283f8c7a5158e1b4a390ded6e66196a25edde96147",
            "projection.csv": "2316defddfe5bc38e95a36e74873e0790d0b70d91bc8ad511b23790e46e65f2e",
        },
    ],
]
VERSIONS_C = [c.PARENT, *[x[0] for x in EXPERIMENTS_C]]


def outer(records):
    prepared = c.HERE / "prepared"
    test = c.HERE / "data"
    planner, query = EXPERIMENTS_C
    common = dict(
        parent=c.PARENT, plan_commit=c.PROTOCOL, seed=c.SEED, groups=len(w.TEST)
    )
    prep = ev.metadata(
        prepared,
        "LRC-07c-preparation",
        *planner[:2],
        c.PREP,
        dict(
            **common,
            inventory_sha256=w.PLAN,
            candidates=c.CANDIDATES,
            inference_prompts=0,
            roundtrips=3 * c.COUNT,
            rows={"scores.csv": c.SIZE, "queries.csv": len(w.TEST) * 16},
        ),
        planner[2],
    )
    ev.check_direct(prep, [])
    obj = w.manifest()
    maps = c.reconstruct(prepared, obj)
    templates, _ = c.template_hash(obj, maps, c.winner())
    require(prep["inputs_sha256"] == templates, "templates")
    panel = ev.metadata(
        test,
        "LRC-07c",
        *query[:2],
        c.RAW,
        dict(
            **common,
            panel_sha256=w.PLAN,
            prepared_sha256=ev.sha(prepared / "run.json"),
            selected_sha256=ev.sha(c.CAL),
            queries_sha256=ev.sha(prepared / "queries.csv"),
            style=c.winner(),
            inputs_sha256=templates,
            prompts=c.COUNT,
            rows={name: c.COUNT // 4 for name in c.RAW},
            geometry=0.0,
            vector_sha256=hashlib.sha256().hexdigest(),
        ),
        query[2],
    )
    ev.check_direct(
        panel,
        [
            [i, kind, 4, arm]
            for i in (32, 127)
            for kind in c.METHODS
            for arm in ("map", "split")
        ],
    )
    require(
        ev.stamp(records[-1]["ended_utc"])
        <= ev.stamp(prep["started_utc"])
        <= ev.stamp(prep["ended_utc"])
        <= ev.stamp(panel["started_utc"]),
        "timing C",
    )
    return [prep, panel]


D_SOURCE = (
    B_SOURCE
    + A_SOURCE
    + ["audit07.py", "projection/prepared/pool.json"]
    + [
        "reuse/" + k
        for k in (
            "protocol.md",
            "plan_reuse.py",
            "measure_reuse.py",
            "score_reuse.py",
            "smoke_reuse.py",
            "test_reuse.py",
        )
    ]
)
EXPERIMENTS_D = [
    [
        "1c7df16947a63654706a037e5a7b1856aaabe5e2",
        "ae2117678a6827f60c39c752bd8400d094e9c5ac",
        {
            "actions.csv": "e4e4b373e5aa3da3cdda1280465aecda75801aebe73260bebdf800bd920ba4bb",
            "chosen.csv": "327327b2b8d1086844af8414bd1c92c966a1cab26ade468af4d769227d37c899",
            "projection.csv": "5800d765e67a0bc432495d912776a2d14ffbd912801967b228919fcc786c01f3",
        },
    ],
    [
        "995402542c0c6e7b237b94c952c715f05372b964",
        "77ef612627f12ff4f7f218c0b9155b07b9715691",
        {
            "labels.csv": "84b39d6f5de05f20f3daa720c548eb73e400d7e4680390c41360de8db00e72cd",
            "output.csv": "106f51a4e361b8a0728975d8cf8cdb72eaf23802ad11a942e840939a30bff223",
        },
    ],
]
BLIND_D = "54e60a8da104b51f733fc4f88d4301840f7b61e4"
DETAIL_D = "a0aace046659e66fffe3a90c0a1d965bc7b5dcf4"
VERSIONS_D = [d.PARENT, d.PROTOCOL, *[x[0] for x in EXPERIMENTS_D], DETAIL_D, BLIND_D]


def check_reuse(records):
    planner, query = EXPERIMENTS_D
    common = dict(
        parent=d.PARENT,
        plan_commit=d.PROTOCOL,
        seed=d.SEED,
        inputs_sha256=d.TEMPLATES,
        estimates_sha256=d.ESTIMATES,
        truth_sha256=d.TRUTH,
        pool_sha256=d.POOL_HASH,
        groups=len(d.GROUPS),
        source_vectors=d.GEOMETRY,
    )
    prep = ev.metadata(
        d.PREPARED,
        "LRC-07d-preparation",
        *planner[:2],
        d.PREP,
        dict(**common, inference_prompts=0, rows=d.P_ROWS),
        planner[2],
    )
    ev.check_direct(prep, [])
    ref = json.loads((d.SOURCE / "run.json").read_bytes())
    require(ref["vector_sha256"] == d.GEOMETRY, "hidden vectors from 06e")
    test = ev.metadata(
        d.DATA,
        "LRC-07d",
        *query[:2],
        d.RAW,
        dict(
            **common,
            prepared_sha256=ev.sha(d.PREPARED / "run.json"),
            chosen_sha256=ev.sha(d.PREPARED / "chosen.csv"),
            prompts=d.PROMPTS,
            rows=d.ROWS,
        ),
        query[2],
    )
    ev.check_direct(
        test,
        [
            [i, f, style, arm]
            for i, f in sorted(a.DIRECT)
            for style in d.STYLES
            for arm in d.r.ARMS
        ],
    )
    require(
        ev.stamp(records[-1]["ended_utc"])
        <= ev.stamp(prep["started_utc"])
        <= ev.stamp(prep["ended_utc"])
        <= ev.stamp(test["started_utc"]),
        "timing D",
    )
    return [prep, test]


def receipts():
    ev.check_inventory(HERE, EXTRA)
    experiment = ev.metadata(
        RAW,
        "LRC-07a",
        RUN_A,
        TREE_A,
        a.FILES,
        dict(
            seed=a.SEED,
            marker="L",
            parent=a.PARENT,
            plan_commit=PLAN_A,
            estimates_sha256=a.FROZEN,
            panel_sha256=a.PLAN,
            inputs_sha256=a.INPUTS,
            planes=96,
            rows=a.COUNTS,
            prompts=82944,
        ),
        HASH_A,
    )
    ev.check_direct(
        experiment, [[i, f, arm] for i, f in sorted(a.DIRECT) for arm in a.ARMS]
    )
    marked = ev.metadata(
        ALT,
        "LRC-07a",
        RUN_A,
        TREE_A,
        a.FILES,
        dict(
            seed=a.SEED,
            marker="U",
            parent=a.PARENT,
            plan_commit=PLAN_A,
            estimates_sha256=a.FROZEN,
            panel_sha256=a.SWAP_PLAN,
            inputs_sha256=a.SWAP_INPUTS,
            planes=96,
            rows=a.COUNTS,
            prompts=165888 // 2,
        ),
        HASH_M,
    )
    ev.check_direct(
        marked, [[i, f, arm] for i, f in sorted(a.DIRECT) for arm in a.ARMS]
    )
    require(
        experiment["vector_sha256"] == marked["vector_sha256"]
        and ev.stamp(experiment["ended_utc"]) <= ev.stamp(marked["started_utc"]),
        "fixed geometry",
    )
    records = [experiment, marked]
    selection = WORD / "pilot/winner.json"
    winner = json.loads(selection.read_bytes())["style"]
    require(winner in w.STYLES, "winning delimiter")
    for stage, (commit, tree, hashes) in zip(
        ("pilot", "calibrate", "apply"), EXPERIMENTS, strict=True
    ):
        settings = dict(
            parent=w.VERSION,
            seed=w.SEED,
            plan_commit=PLAN_B,
            stage=stage,
            panel_sha256=w.PLAN,
            inputs_sha256=w.TEMPLATES,
            rows=w.counts(stage),
        )
        if stage == "pilot":
            settings.update(roundtrips=1179648, groups=32, styles=list(w.STYLES))
        else:
            settings.update(
                pilot_decision_sha256=ev.sha(selection), groups=96, styles=[winner]
            )
        if stage == "apply":
            settings["selected_sha256"] = ev.sha(WORD / "calibrate/selected.csv")
        panel = ev.metadata(
            WORD / stage,
            "LRC-07b",
            commit,
            tree,
            list(w.counts(stage)),
            settings,
            hashes,
        )
        ev.check_direct(panel, w.reference(stage, settings["styles"]))
        if stage == "apply":
            require(
                panel["vector_sha256"] == hashlib.sha256().hexdigest()
                and panel["geometry"] == 0,
                "no continuous query on evaluation",
            )
        require(
            ev.stamp(records[-1]["ended_utc"]) <= ev.stamp(panel["started_utc"]),
            "timing",
        )
        records.append(panel)
    records.extend(outer(records))
    return records + check_reuse(records)


def history(records):
    sequence = [
        a.PARENT,
        PLAN_A,
        RUN_A,
        BLIND,
        w.VERSION,
        PLAN_B,
        EXPERIMENTS[0][0],
        c.PROTOCOL,
        *[x[0] for x in EXPERIMENTS[1:]],
        *VERSIONS_C,
        *VERSIONS_D,
    ]
    ev.history(
        sequence,
        [
            (rec, [HERE / name for name in src + EXTRA])
            for rec, src in zip(
                records,
                (
                    A_SOURCE,
                    A_SOURCE,
                    B_SOURCE,
                    B_SOURCE,
                    B_SOURCE,
                    C_SOURCE,
                    C_SOURCE,
                    D_SOURCE,
                    D_SOURCE,
                ),
                strict=True,
            )
        ],
    )
    _, run, pilot, calibration, test, prep, panel, chosen, reused = records
    frozen = calibration["commit"]
    selected = test["commit"]
    require(
        ev.stamp(run["ended_utc"])
        < ev.authored(BLIND)
        < ev.authored(w.VERSION)
        < ev.authored(PLAN_B),
        "blind vs score timing",
    )
    require(
        ev.stamp(pilot["ended_utc"]) < ev.authored(frozen)
        and ev.stamp(calibration["ended_utc"]) < ev.authored(selected),
        "selection prior to application",
    )

    def unique(version, names):
        for name in names:
            require(
                ev.git("cat-file", "blob", version + ":experiments/lrc07/" + name)
                == (HERE / name).read_bytes(),
                "locked file " + name,
            )

    unique(PLAN_A, A_FILES)
    unique(
        BLIND,
        [
            folder + "/" + name
            for folder in ("data", "marked")
            for name in [*a.FILES, "run.json", "predictions.csv"]
        ],
    )
    unique(w.VERSION, ["data/decision.json"])
    unique(PLAN_B, B_FILES)
    unique(c.PROTOCOL, ["projection/protocol.md"])
    require(
        ev.stamp(pilot["started_utc"])
        < ev.authored(c.PROTOCOL)
        < ev.stamp(pilot["ended_utc"]),
        "plan C timing",
    )
    for version, stage in ((frozen, "pilot"), (selected, "calibrate")):
        unique(
            version,
            [
                f.relative_to(HERE).as_posix()
                for f in (WORD / stage).iterdir()
                if f.is_file() and not f.name.startswith(".")
            ],
        )
    require(
        ev.stamp(test["ended_utc"]) < ev.authored(c.PARENT)
        and ev.stamp(prep["ended_utc"]) < ev.authored(panel["commit"]),
        "C preparation and evaluation order",
    )
    unique(
        c.PARENT,
        [
            f.relative_to(HERE).as_posix()
            for f in (WORD / "apply").iterdir()
            if f.is_file() and not f.name.startswith(".")
        ],
    )
    unique(
        panel["commit"],
        ["projection/breakdown.md"]
        + [
            f.relative_to(HERE).as_posix()
            for f in (c.HERE / "prepared").iterdir()
            if f.is_file() and not f.name.startswith(".")
        ],
    )
    require(
        ev.stamp(panel["ended_utc"]) < ev.authored(d.PARENT)
        and ev.stamp(chosen["ended_utc"]) < ev.authored(reused["commit"])
        and ev.stamp(reused["ended_utc"]) < ev.authored(BLIND_D),
        "07d timing",
    )
    unique(d.PARENT, ["projection/data/decision.json", "projection/data/summary.csv"])
    unique(d.PROTOCOL, ["reuse/protocol.md"])
    unique(
        reused["commit"],
        [
            f.relative_to(HERE).as_posix()
            for f in d.PREPARED.iterdir()
            if f.is_file() and not f.name.startswith(".")
        ],
    )
    unique(
        BLIND_D,
        [
            "reuse/data/" + name
            for name in ("run.json", "output.csv.gz", "labels.csv", "predictions.csv")
        ],
    )
    require(
        ev.stamp(reused["started_utc"])
        < ev.authored(DETAIL_D)
        < ev.stamp(reused["ended_utc"]),
        "06e source grouping before reuse completion",
    )
    unique(
        DETAIL_D,
        ["reuse/source-groups.md", "reuse/source_groups.py", "reuse/audit/source.csv"],
    )
    print("Recorded ancestry, phase timing, code and input decisions match.")


def replay():
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp)
        revisit07.export(revisit07.OLD, output / "prior.csv")
        ev.same(HERE, output, ["prior.csv"])
        bits = output / "predictions.csv"
        decode07.run(RAW / "output.csv", bits)
        result = score07.score(RAW, bits, output, a.manifest(), a.read_a())
        ev.same(
            RAW,
            output,
            [
                "predictions.csv",
                "decision.json",
                "groups.csv",
                "active.csv",
                "paired.csv",
                "summary.csv",
                "mirrors.csv",
            ],
        )
        print(
            "LRC-07a",
            {
                name: {metric: res["supported"] for metric, res in result[name].items()}
                for name in a.FROZEN
            },
        )
        alt = output / "marked"
        alt.mkdir()
        bits_m = alt / "predictions.csv"
        decode07.run(ALT / "output.csv", bits_m)
        result = score07.score(ALT, bits_m, alt, a.manifest(True), a.read_a())
        ev.same(
            ALT,
            alt,
            [
                "predictions.csv",
                "decision.json",
                "groups.csv",
                "active.csv",
                "paired.csv",
                "summary.csv",
                "mirrors.csv",
            ],
        )
        print(
            "LRC-07a marker U",
            {
                name: {metric: res["supported"] for metric, res in result[name].items()}
                for name in a.FROZEN
            },
        )
        joint = contrast07.calculate(HERE, output, bits={"L": bits, "U": bits_m})
        ev.same(HERE, output, ["quartets.csv", "contrast.json"])
        print("Eight queries", {k: v["supported"] for k, v in joint["eight"].items()})
        obj = w.manifest()
        styles = tuple(w.STYLES)
        for stage, where in [("pilot", "pilot"), ("calibrate", "apply")]:
            source = WORD / stage
            folder = output / stage
            folder.mkdir()
            chosen = folder / "selected.csv"
            sel.write(source, chosen)
            ev.same(source, folder, ["selected.csv"])
            pilot = stage == "pilot"
            result = score.calculate(
                source, WORD / where, chosen, folder, obj, pilot, styles
            )
            ev.same(
                WORD / where,
                folder,
                [
                    "reading.csv",
                    "summary.csv",
                    "groups.csv",
                    "winner.json" if pilot else "decision.json",
                ],
            )
            if pilot:
                styles = (result["style"],)
                print("LRC-07b pilot delimiter", styles[0])
            else:
                print(
                    "LRC-07b",
                    {name: result[name] for name in ("recovered", "binary", "leader")},
                )
        example.display(output)
        ev.same(w.HERE / "examples", output, ["examples.json"])
        audit_dir = output / "audit"
        audit_dir.mkdir()
        audit07.audit(audit_dir)
        ev.same(
            HERE / "audit", audit_dir, ["continuous.csv", "pilot.csv", "applied.csv"]
        )
        additional = output / "outer"
        result = sc.calculate(c.HERE / "data", additional)
        ev.same(
            c.HERE / "data", additional, ["groups.csv", "summary.csv", "decision.json"]
        )
        print(
            "LRC-07c",
            {k: {m: result[k][m]["supported"] for m in sc.METRICS} for k in c.METHODS},
        )
        outer07.audit(additional / "audit")
        ev.same(
            c.HERE / "audit",
            additional / "audit",
            ["breakdown.csv", "conditions.csv", "surfaces.json", "examples.json"],
        )
        reuse = output / "reuse"
        reuse.mkdir()
        predictions = reuse / "predictions.csv"
        sd.predict(d.DATA, predictions)
        ev.same(d.DATA, reuse, ["predictions.csv"])
        result = sd.calculate(d.DATA, predictions, reuse)
        ev.same(d.DATA, reuse, ["groups.csv", "summary.csv", "decision.json"])
        groups_d.record(reuse / "audit")
        ev.same(
            d.HERE / "audit",
            reuse / "audit",
            ["source.csv", "breakdown.csv", "cases.json"],
        )
        trace.report(reuse / "audit")
        ev.same(d.HERE / "audit", reuse / "audit", ["transitions.csv", "surfaces.json"])
        print("LRC-07d", {k: result[k] for k in ("primary", "stronger")})
        print("Raw digests, controls and reconstructed tables agree.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--history", action="store_true")
    args = cli.parse_args()
    records = receipts()
    if args.history:
        history(records)
    replay()
