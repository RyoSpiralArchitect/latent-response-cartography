"""LRC-06 offline replay. Run with Python 3.12 -I -S, add --history in a full clone."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "rotation"))
sys.path.insert(0, str(HERE / "roles"))
sys.path.insert(0, str(HERE / "transfer"))
import score_roles
import score_transfer
import unchanged
import plan_roles as roles
import plan_transfer as tr
import analyze06
import audit06
import resolution06
import evidence06 as ev
import estimate_rot
import plan_rot as r
import score_rot
from panel06 import d, p, require
import panel06 as h

PORT = HERE / "data"
ROT = HERE / "rotation/data"
PRE_TREE = "0cf3501c554c342b002519ad19be6561a84c3510"
PLAN = "9e7ad4697643955aec85fc2624ddae5da2750b0a"
EXEC = "05d7f40d6a167480ea8aef40dd131ed5fc80c951"
TREE = "0be29344d076524790367ea4cd28c6e54cd60d34"
ROT_PLAN = "21aebfb461919b06e4b207023eb2f5276a5b2bf2"
ROT_EXEC = "9d966733cc9f6aa1be29b4d2bc96fd8b911afb5e"
ROT_TREE = "95c5adc76584ca8af6ef968e7498c53cfd96f288"
EXTRA_PLAN = "bfa7a0ac4dd919a1e4f02c400911438e3e4f144d"
ROLE_D = HERE / "roles/data"
TRANSFER = HERE / "transfer/data"
BASE_B = "f3244b43743046476bb82dca4a3d356369fe6628"
PLAN_D = "e6a3cc866640799f7779a0c0c878214aaa0c5c2c"
ROT_FREEZE = "01f4bbd860ad724a7b4f4713a1330ee3d8220a89"
EXEC_D = "bcef23d2c946ff0e9ae58699814d038063fbd96d"
TREE_D = "6182df3d5f3d2cc1f783b10a41ead6455372a065"
BASE_C = "506050fd81baeb9985b1dd0b100cf683f577032c"
PLAN_E = "78be819dc6b51cfc036f8156e0df96a9195492c6"
EXEC_E = "0e9b0e31b570747b6b8f4c327ead5995d7b6a105"
TREE_E = "456a274bf1c8c92fc11cb1c55712f2f249866759"
AUX = "84ac4a369edfbfc7a678a6767061af297af33469"
FROZEN_E = "3021285853d3da5e9ad78b970d4e0c5304dfeb13"
ROLE_HASH = {
    "context.csv": "cc4dbf028c3aa20d1750637ec18b1cf1061381aed7b2c713a2e56487e78d5d1d",
    "solo.csv": "9865b467b5b9664f5c371e749ca7540ff6d67e2c90ebd63f6632b56cba6203d1",
}
TRANSFER_HASH = {
    "new/run.json": "416283e6a56fa680f4f338d4a70560adf8a231dd138ff10c8416ea1d68c4f9c7",
    "paired/run.json": "4d29c60560be20c3909731b769a03c762dc58d0a4f415dc395c4371f7ba0b7e0",
}
MATCH_HASH = {
    "pairs.csv": "2afe73f146a515c43095c9bb0d850f6e859c67c4ad2ef6d9659ab384a44aa50d",
    "solo.csv": "5e61168d34407090385070cb2012b691f02bd51127479449437742bddabcd48a",
    "targets.csv": "75b373225a2e93eebb9d17f1ed37efa09fa73bba9aa1d1c077148ae391127329",
}
NEW_HASH = {
    "pairs.csv": "34c52c64702dc109d113562e066731693d52bbdee8045044cb70f857b4a7b153",
    "solo.csv": "ffea49c042074c10a21991238a177b7757ccf5c259dd7ab4aac8e3ad5532324d",
    "targets.csv": "cb4abde0bff38f096cf4bf93cd63cacad5ca5bfcbca3da6eec79129e9ac8c720",
}
SEQUENCE = (
    d.PARENT,
    h.PILOT_COMMIT,
    PLAN,
    EXEC,
    ROT_PLAN,
    ROT_EXEC,
    EXTRA_PLAN,
    BASE_B,
    PLAN_D,
    ROT_FREEZE,
    EXEC_D,
    BASE_C,
    PLAN_E,
    EXEC_E,
    AUX,
    FROZEN_E,
)
PRE_HASH = {
    "selection.json": h.PILOT_SHA,
    "solo.csv": "b732746be364171ec5d4540ef0ff63c1a439a8e61ef10b7eff1bb1a807cbfb9b",
}
MAIN_HASH = {
    "context.csv": "b6d6670558bf0c533eddbc69cee7ae6de3f4735712e0d8fe6303e7216e75255c",
    "solo.csv": "fd1a47635b178c23e2e37b7e8f6578196768e6b8466d90e43456f41dd874ae0b",
}
ROT_HASH = {
    "pairs.csv": "4fbd91f9d74eddef48be52d4a67feae0b67576780275b69a4187d088f2cd490f",
    "solo.csv": "5e61168d34407090385070cb2012b691f02bd51127479449437742bddabcd48a",
    "targets.csv": "75b373225a2e93eebb9d17f1ed37efa09fa73bba9aa1d1c077148ae391127329",
}

EXTRA = """../lrc00/pilot.py ../lrc00/hashes.txt ../lrc00b/requirements.lock
../lrc02/measure.py ../lrc02/panel.py ../lrc03/acquire.py ../lrc03/gap.py
../lrc04/prior04.py ../lrc04/layout04.py ../lrc05/data/run.json ../lrc05/frames.json
../lrc05/plan05.py ../lrc05/schema05.py ../lrc05/circuit05.py ../lrc05/evidence.sha256""".split()
PRE_CODE = "pilot.md design06.py model06.py pilot06.py test_pilot06.py".split()
MAIN_CODE = (
    PRE_CODE
    + "protocol.md frames.json panel06.py measure06.py smoke06.py read06.py stats06.py score06.py analyze06.py test_score06.py".split()
)
ROT_CODE = (
    MAIN_CODE
    + ["audit06.py", "test_audit06.py"]
    + [
        "rotation/" + k
        for k in "protocol.md frames.json plan_rot.py estimate_rot.py measure_rot.py score_rot.py smoke_rot.py test_rot.py".split()
    ]
)


ROLE_CODE = ROT_CODE + [
    "roles/" + name
    for name in "protocol.md inventory.json plan_roles.py measure_roles.py smoke_roles.py score_roles.py test_roles.py".split()
]
TRANSFER_CODE = (
    ROT_CODE
    + [
        "roles/plan_roles.py",
        "rotation/data/run.json",
        "rotation/data/targets.csv",
        "rotation/data/solo.csv",
        "rotation/data/estimates.csv",
        "rotation/data/groups.csv",
    ]
    + [
        "transfer/" + name
        for name in "protocol.md vocab.json plan_transfer.py measure_transfer.py score_transfer.py test_transfer.py smoke_transfer.py".split()
    ]
)


def check():
    ev.check_inventory(HERE, EXTRA)
    h.check_selection()
    base = ev.metadata(
        HERE / "pilot",
        "LRC-06a",
        h.PILOT_COMMIT,
        PRE_TREE,
        ("solo.csv", "selection.json"),
        dict(
            parent=d.PARENT, steps=list(range(7)), seed=d.PILOT, planes=64, inputs=1792
        ),
        PRE_HASH,
    )
    require(
        len(base["direct"]) == 2 and all(0 <= e <= 1e-8 for e in base["direct"]),
        "pilot direct",
    )
    main = ev.metadata(
        PORT,
        "LRC-06b",
        EXEC,
        TREE,
        ("solo.csv", "context.csv"),
        dict(
            parent=d.PARENT,
            plan_commit=PLAN,
            seed=d.SEED,
            steps=[0, 2, 5],
            panel_sha256=h.PLAN,
            inputs_sha256=h.INPUTS,
            planes=128,
            solo=1536,
            context=491520,
        ),
        MAIN_HASH,
    )
    rot = ev.metadata(
        ROT,
        "LRC-06c",
        ROT_EXEC,
        ROT_TREE,
        r.FILES,
        dict(
            parent=d.PARENT,
            plan_commit=ROT_PLAN,
            seed=r.SEED,
            target_seed=r.TARGET,
            held_seed=r.HOLD,
            h=1 / 32,
            dimension=8,
            panel_sha256=r.PLAN,
            inputs_sha256=r.INPUTS,
            planes=96,
            rows=r.SIZE,
        ),
        ROT_HASH,
    )
    require(
        ev.stamp(base["ended_utc"])
        < ev.stamp(main["started_utc"])
        < ev.stamp(main["ended_utc"])
        < ev.stamp(rot["started_utc"]),
        "phase order",
    )
    for run, n, solo, kinds in ((main, 128, -1, range(5)), (rot, 96, "solo", r.ARMS)):
        cells = []
        for i, frames in ((0, (0, 4)), (n - 1, (3, 7))):
            cells.append([i, -1, solo])
            cells.extend([i, f, j] for f in frames for j in kinds)
        ev.check_direct(run, cells)
    role = ev.metadata(
        ROLE_D,
        "LRC-06d",
        EXEC_D,
        TREE_D,
        ("solo.csv", "context.csv"),
        dict(
            parent=BASE_B,
            plan_commit=PLAN_D,
            panel_sha256=roles.PLAN,
            inputs_sha256=roles.INPUTS,
            seed=roles.SEED,
            context=245760,
            solo=384,
            steps=[2],
            planes=96,
        ),
        ROLE_HASH,
    )
    cells = []
    for i, frames in ((0, (0, 4)), (95, (3, 7))):
        cells.append([i, -1, -1])
        cells.extend([i, f, j] for f in frames for j in range(20))
    ev.check_direct(role, cells)
    outer = json.loads((TRANSFER / "run.json").read_bytes())
    require(
        not outer.get("synthetic")
        and (outer["commit"], outer["tree"], outer["plan_commit"])
        == (EXEC_E, TREE_E, PLAN_E)
        and (outer["context"], outer["solo"]) == (221184, 1728)
        and outer["sha256"] == TRANSFER_HASH,
        "transfer run",
    )
    panels = []
    for k, (name, offset, hashes) in enumerate(
        zip(tr.PANELS, (0, tr.OFFSET), (MATCH_HASH, NEW_HASH), strict=True)
    ):
        run = ev.metadata(
            TRANSFER / name,
            "LRC-06e",
            EXEC_E,
            TREE_E,
            r.FILES,
            dict(
                parent=BASE_C,
                plan_commit=PLAN_E,
                panel_sha256=tr.PLAN,
                inputs_sha256=tr.INPUTS,
                seed=r.SEED + offset,
                planes=96,
                target_seed=r.TARGET + offset,
                held_seed=r.HOLD + offset,
                dimension=8,
                h=1 / 32,
                subpanel=name,
                new_isolated=1728 * k,
                rows=r.SIZE,
            ),
            hashes,
        )
        cells = []
        for i, frames in ((0, (0, 4)), (95, (3, 7))):
            if k:
                cells.append([i, -1, "solo"])
            cells.extend([i, f, arm] for f in frames for arm in r.ARMS)
        ev.check_direct(run, cells)
        require(outer["geometry_hashes"][k] == run["vector_sha256"], "geometry")
        panels.append(run)
    require(
        panels[0]["vector_sha256"] == rot["vector_sha256"] == tr.VECTORS
        and panels[1]["vector_sha256"] != tr.VECTORS,
        "matching",
    )
    for x, y in zip((rot, role, panels[0]), (role, panels[0], panels[1]), strict=True):
        require(ev.stamp(x["ended_utc"]) <= ev.stamp(y["started_utc"]), "timing")
    require(
        ev.stamp(outer["started_utc"]) <= ev.stamp(panels[0]["started_utc"])
        and ev.stamp(panels[1]["ended_utc"]) <= ev.stamp(outer["ended_utc"]),
        "panel times",
    )
    return base, main, rot, role, outer


def history(records):
    base, main, rot, role, outer = records
    ev.history(
        SEQUENCE,
        [
            (meta, [HERE / name for name in files + EXTRA])
            for meta, files in zip(
                records,
                (PRE_CODE, MAIN_CODE, ROT_CODE, ROLE_CODE, TRANSFER_CODE),
                strict=True,
            )
        ],
    )
    require(
        ev.stamp(base["ended_utc"]) < ev.authored(PLAN) < ev.authored(EXEC),
        "06b plan timing",
    )
    require(
        ev.stamp(main["started_utc"])
        < ev.authored(ROT_PLAN)
        < ev.authored(ROT_EXEC)
        < ev.authored(EXTRA_PLAN)
        < ev.stamp(main["ended_utc"]),
        "06c timing",
    )
    require(
        ev.stamp(main["ended_utc"])
        < ev.authored(BASE_B)
        < ev.authored(PLAN_D)
        < ev.authored(EXEC_D),
        "roles timing",
    )
    require(
        ev.stamp(rot["ended_utc"]) < ev.authored(ROT_FREEZE) < ev.authored(BASE_C),
        "estimation timing",
    )
    require(
        ev.stamp(role["started_utc"])
        < ev.authored(PLAN_E)
        < ev.authored(EXEC_E)
        < ev.stamp(role["ended_utc"]),
        "transfer timing",
    )
    require(
        ev.stamp(outer["started_utc"])
        < ev.authored(AUX)
        < ev.stamp(outer["ended_utc"])
        < ev.authored(FROZEN_E),
        "auxiliary timing",
    )
    for version, files in [
        (AUX, ("transfer/unchanged.md",)),
        (
            FROZEN_E,
            ("transfer/data/paired/estimates.csv", "transfer/data/new/estimates.csv"),
        ),
        (BASE_B, ("data/decision.json", "result-b.md")),
        (PLAN_D, ("roles/plan_roles.py", "roles/protocol.md", "roles/inventory.json")),
        (ROT_FREEZE, ("rotation/data/estimates.csv",)),
        (BASE_C, ("rotation/data/decision.json", "rotation/README.md")),
        (
            PLAN_E,
            (
                "transfer/protocol.md",
                "transfer/plan_transfer.py",
                "transfer/vocab.json",
            ),
        ),
        (
            PLAN,
            (
                "frames.json",
                "protocol.md",
                "panel06.py",
                "pilot/run.json",
                "pilot/selection.json",
                "pilot/solo.csv",
            ),
        ),
        (EXTRA_PLAN, ("resolution.md", "resolution06.py", "test_resolution06.py")),
        (
            ROT_PLAN,
            (
                "rotation/protocol.md",
                "rotation/frames.json",
                "rotation/plan_rot.py",
                "audit06.py",
            ),
        ),
    ]:
        for name in files:
            require(
                ev.git("cat-file", "blob", version + ":experiments/lrc06/" + name)
                == (HERE / name).read_bytes(),
                "locked file " + name,
            )
    print("Recorded ancestry, phase timing and runner sources agree.")


def replay():
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        plan = r.manifest()
        panel = json.loads((HERE / "frames.json").read_bytes())
        require(
            p.base.digest(HERE / "frames.json") == h.PLAN
            and h.check(panel) == h.INPUTS,
            "06b templates",
        )
        result = analyze06.calculate(PORT, out, panel)
        counts = audit06.audit(PORT, out)
        resolution06.calculate(PORT, out, panel)
        ev.same(
            PORT,
            out,
            [
                "summary.csv",
                "choices.csv",
                "edges.csv",
                "decision.json",
                "resolution.csv",
                "trace.json",
            ],
        )
        print(
            "LRC-06b. Eligible, successes, unsigned, split",
            counts,
            "supported",
            result["supported"],
        )
        rot = out / "rotation"
        rot.mkdir()
        estimates = rot / "estimates.csv"
        estimate_rot.extract(ROT, estimates, plan)
        rotated = score_rot.score(ROT, estimates, rot, plan)
        ev.same(ROT, rot, ["estimates.csv", "groups.csv", "decision.json"])
        print(
            "LRC-06c.",
            rotated["eligible"],
            "eligible, mean cosine",
            rotated["estimates"]["A_cos"],
            rotated["estimates"]["B_cos"],
            "supported",
            rotated["supported"],
        )

        out_d = out / "roles"
        rd = score_roles.calculate(ROLE_D, out_d)
        ev.same(
            ROLE_D,
            out_d,
            [
                "choices.csv",
                "decision.json",
                "edges.csv",
                "effects.csv",
                "summary.csv",
                "switches.csv",
            ],
        )
        print("LRC-06d. Overall", rd["supported"], "leading role", rd["leading"])
        out_e = out / "transfer"
        plans = tr.manifest()
        score_transfer.estimate(TRANSFER, out_e, plans)
        score_transfer.score(TRANSFER, out_e, plans)
        unchanged.write(out_e / "unchanged.csv")
        ev.same(TRANSFER, out_e, ["change.json", "unchanged.csv"])
        for name in tr.PANELS:
            ev.same(
                TRANSFER / name,
                out_e / name,
                ["estimates.csv", "groups.csv", "decision.json"],
            )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--history", action="store_true")
    args = cli.parse_args()
    receipts = check()
    if args.history:
        history(receipts)
    replay()
