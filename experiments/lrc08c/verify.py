"""Rebuild LRC-08B, 08B-N and 08C from archived outputs. No model or third-party imports."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plan_c as c
from plan_c import q, require, DATA, BASE
from plan import ev
import attempts
import widths
import prior
import landmarks
import order
import hashlib
import lookback
import primary
import describe
import audit
import locations

INPUTS = "e98bc7806bd2cd004725fd78e5e749919d1ac519"
RUN = "c21c87fc8acb2ed22c93fde7953a825c4865bedc"
TREE = "524221f1b580302aef69e4a7b859dbaa6a84c783"
SUPPLEMENT = "0fda20bf3a82150fa37740e6ada817f8fdf0d627"
TRACING = "cfb8f86739abfc9d66501dda3713f7d14d7fe3fb"
READER = "82526a2a2486d9ac60f918526a61ed047a2279c0"
COORDINATES = "0d9eca210bee96bbd85e1cdb772a74e37de81726"
ATLAS = "0fc233e6c6e5f58cc4383029dca775335e0fca62"
C_RUN = "d2b4b284509a95ea8f0be4b1f3acd05e7c445c1d"
C_TREE = "4b9d4e04a31cc3c14c11b8817cbba26c00a57750"
ARCHIVE = "9a1dc13dd9d95358387a0f9b126d13141f1a1f26"
RESULT = "8726a7010f2eb2ab2cdcd16114490b5b4cce5a83"
HASHES = {
    "AB.csv": "3c9dc08caf70999e67f9dfeb799db7e4ae20815e9a6449bbffddf682879b4797",
    "AC.csv": "1eba0494d54447aacaac167b8d0db584e96f711b2f2abc40e230754b79ab49db",
    "BD.csv": "66388bd90aefc969129991a980b9a87b06cafa2e5b29a43c50d3381a62edd541",
    "CD.csv": "ff74bbff086b4952fec36f6b0cd062e0d83bd171081d3503e96b2269c1e02930",
    "aim.csv": "ae0fdca35332f959e4cdbd04b0b20dc5de04c398f081b9e57bc95f0b079a3b7f",
    "arc.csv": "0a68f2ec907f36e80a58c0dd7e3aa063d3de406861178589445dc0970e767918",
    "bridge.csv": "0634284ed651b2035b6ba3ed75278572e63b578b4033f70e6961f26eff4ba2d7",
    "close.csv": "eaf097b8bcb91f533f27cbe9c029b8cf0a08691d4a194229a3e251ac00250f74",
    "labels.csv": "513b53cd445ec235c6d072afc260ff753374227250a68d22d6a57c43b7de8fa5",
    "ray.csv": "8ca5ffe3901639415f90ec3a6a70b1a25d5d6b4565f566cfeda1d7db007beb7b",
    "sham.csv": "663639dbc28e69db0ed5b48152040b7d3b87412ab2c3eee4f0da692dd7b69229",
    "split.csv": "96bd4927133ed9e875ffbf685e8cae1cb077fb1b1dc6d07e7f0b28c469ab9aca",
    "turn.csv": "77b3359b550f9b335f8c4776e58bdf95d09fb17903b40b3823a0c2860c3196a2",
    "widths.csv": "56b0b33e22dd50c0c2c0a1fb15d88d7d089e2770b91e39c4c26d3a42e4dafa05",
}
START = "36e470ebefef2fdb6e500711a3eed5ab85285c4e26152df70ef66285a7cd7c79"
END = "3c38e9cacd930c798a8ec7fbc3eaf115fe3a16e68198a1fd581c7b0a06c782bd"
PREREQS = """../lrc00/pilot.py ../lrc00/hashes.txt ../lrc00b/requirements.lock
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
../lrc07/reuse/audit/surfaces.json
../lrc06/transfer/data/new/targets.csv ../lrc08/plan08.py ../lrc08/inputs.json
../lrc08/vectors.json ../lrc08/data/output.csv.gz ../lrc08/data/labels.csv
../lrc08/data/run.json ../lrc08/effects08.py ../lrc08/evidence.sha256""".split()


def b_files():
    return sorted(
        p.relative_to(BASE).as_posix()
        for p in BASE.rglob("*")
        if p.is_file()
        and p.suffix != ".pyc"
        and not any(
            x.startswith(".") or x == "__pycache__" for x in p.relative_to(BASE).parts
        )
    )


PRIOR = PREREQS + ["../lrc08b/" + s for s in b_files()]
BEFORE = ["protocol.md", "lookback.py", "lookback.csv"]
FIXED = "plan.py inputs.json placement.py smoke08b.py transitions.py".split()
SCORING = "measure08b.py primary.py test_boundary.py preflight.md vectors.json".split()
AFTER = "audit.py test_traces.py".split()
BROWSE = "explore.py figures.py viewer.html test_explore.py".split()
C_FIXED = "protocol.md measure_c.py plan_c.py smoke_c.py test_c.py widths.py".split()
RAW = [
    "run.json",
    "start.json",
    *(name if name == "labels.csv" else name + ".gz" for name in c.FILES),
]
TABLES = [*primary.OUTPUTS, *describe.FILES, *locations.FILES, *widths.FILES]


def coefficient_check(info, vectors):
    """Independently recover the rotation geometry using eight coefficients per group."""
    target = q.old.SOURCE / "targets.csv"
    require(ev.sha(target) == info["targets_sha256"], "reference axes")
    basis = defaultdict(list)
    with target.open() as fp:
        for r in csv.DictReader(fp):
            v = basis[int(r["plane"]), r["axis"]]
            require(len(v) == int(r["j"]), "axis order")
            v.append(float(r["weight"]))
    coeff = q.old.coefficients()
    projections = vectors["projection"]
    require(len(projections) == 96, "projection rows")
    errors = []
    for i, rec in enumerate(projections):
        u = coeff[i, "map"]
        d, e = basis[i, "d"], basis[i, "e"]
        require(len(d) == len(e) == len(u) == 8, "coefficient width")
        dot = math.sumprod
        errors.extend([dot(d, d) - 1, dot(e, e) - 1, dot(d, e)])
        if not any(u):
            require(rec is None and i in info["zeros"], "zero projection")
            continue
        require(rec is not None and i not in info["zeros"], "estimated projection")
        a, b = dot(u, d), dot(u, e)
        rest = [x - a * y - b * z for x, y, z in zip(u, d, e, strict=True)]
        c = math.hypot(*rest)
        require(c > 1e-8, "residual length")
        n = [x / c for x in rest]
        # The longest projected standard basis vector has minimum squared
        # loading in the span of d, e and n.
        j = min(range(8), key=lambda k: d[k] ** 2 + e[k] ** 2 + n[k] ** 2)
        require(j == rec[3], "sham index")
        w = [int(k == j) - d[k] * d[j] - e[k] * e[j] - n[k] * n[j] for k in range(8)]
        w = [x / math.hypot(*w) for x in w]
        phi = math.atan2(a, c)
        errors.extend(
            [
                dot(u, u) - 1,
                dot(w, d),
                dot(w, e),
                dot(w, n),
                a - rec[0],
                b - rec[1],
                c - rec[2],
                phi - rec[4],
            ]
        )
        amp = math.sqrt(1 - b * b)
        for t in (phi, *(math.pi * (k / 65536 - 0.5) for k in q.GRID)):
            common = [b * y + amp * math.cos(t) * z for y, z in zip(e, n, strict=True)]
            shift = amp * math.sin(t)
            toward = [a0 + shift * y for a0, y in zip(common, d, strict=True)]
            sham = [a0 + shift * y for a0, y in zip(common, w, strict=True)]
            errors.extend(
                [
                    dot(toward, toward) - 1,
                    dot(sham, sham) - 1,
                    dot(d, toward) - shift,
                    dot(d, sham),
                    dot(e, toward) - b,
                    dot(e, sham) - b,
                    math.dist(n, toward) - math.dist(n, sham),
                ]
            )
            if t == phi:
                errors.append(math.dist(u, toward))
    for k in q.GUARD:
        m, h, _ = q.geometry("AB", k)
        m_cd, h_cd, _ = q.geometry("CD", k)
        m_ray, h_ray, _ = q.geometry("ray", k)
        p, s, _ = q.geometry("arc", k)
        errors.extend(
            [h - h_cd, m_cd - m_ray, h / m - h_ray / m_ray, math.hypot(p, s) - 1]
        )
    err = max(map(abs, errors))
    require(err < 1e-11, "geometric identities")
    return err


def metadata():
    vectors = json.loads((BASE / "vectors.json").read_bytes())
    info = json.loads((BASE / "inputs.json").read_bytes())
    require(info["source_vectors"] == q.old.GEOMETRY, "basis source")
    err = coefficient_check(info, vectors)
    start = json.loads((DATA / "start.json").read_bytes())
    rec = json.loads((DATA / "run.json").read_bytes())
    require(
        ev.sha(DATA / "start.json") == START and ev.sha(DATA / "run.json") == END,
        "receipt files",
    )
    ref = json.loads(ev.REFERENCE.read_bytes())
    require(
        not rec.get("synthetic")
        and rec["experiment"] == "LRC-08C"
        and (rec["commit"], rec["tree"]) == (C_RUN, C_TREE),
        "08C source",
    )
    require(
        all(
            rec[k] == ref[k] for k in (*ev.PINNED, "radius") if k != "attention_softmax"
        )
        and rec["source_sha256"] == ev.d.s.SOURCE
        and rec["reference_softmax"] == ref["attention_softmax"]
        and rec["platform"].startswith("Linux-")
        and "x86_64" in rec["platform"],
        "CPU and lock",
    )
    fields = dict(
        info,
        **c.record(),
        radius=vectors["radius"],
        geometry=vectors["geometry"],
        vector_sha256=vectors["vector_sha256"],
    )
    require(all(rec[k] == v for k, v in fields.items()), "plan or precision drift")
    require(ev.stamp(rec["started_utc"]) < ev.stamp(rec["ended_utc"]), "timing")
    require(
        0 <= rec["geometry"] < 1e-11 and 0 <= rec["live_geometry"] < 1e-11,
        "input geometry",
    )
    require(
        set(p.name for p in DATA.iterdir() if not p.name.startswith("."))
        == set(RAW + TABLES),
        "archive contents",
    )
    require(rec["sha256"] == HASHES and set(HASHES) == set(c.FILES), "receipt hashes")
    for name in c.FILES:
        require(ev.read06.digest(DATA, name) == HASHES[name], name + " raw digest")
        require(
            (DATA / name).is_file() != (DATA / (name + ".gz")).is_file(),
            "one copy " + name,
        )
    completion = set(
        """ended_utc sha256 geometry live_geometry vector_sha256 direct direct_prompts
       reference_cache_prompts total_prompts primary_prompts width_prompts pairs brackets refinements overlap
       max_abs_L max_abs_JS max_bracket_dL""".split()
    )
    require(
        rec.keys() - start.keys() == completion
        and all(rec.get(k) == v for k, v in start.items()),
        "start and end",
    )
    adaptive = c.extra_cost(rec["refinements"], rec["brackets"])
    require(
        2 * rec["direct_prompts"] <= c.RESERVE
        and rec["total_prompts"]
        == c.BASE_INPUTS + c.BRIDGE + adaptive + 2 * rec["direct_prompts"]
        <= q.MAX_Q,
        "reserved budget",
    )
    require(
        0 <= rec["max_abs_L"] <= 1e-8
        and 0 <= rec["max_abs_JS"] <= 1e-10
        and 0 <= rec["max_bracket_dL"] <= 1e-8,
        "repeat tolerance",
    )
    return rec, err


def prehistory(first, num):
    prefix = [
        q.PARENT,
        q.PROTOCOL,
        INPUTS,
        RUN,
        SUPPLEMENT,
        TRACING,
        READER,
        COORDINATES,
        ATLAS,
        attempts.PROBE_PLAN,
        attempts.PROBE,
        c.SOURCE,
        c.PROTOCOL,
        C_RUN,
    ]
    require((first["commit"], first["tree"]) == (RUN, TREE), "08B source")
    ev.history(
        prefix,
        [
            (first, [BASE / name for name in BEFORE + FIXED + SCORING + PREREQS]),
            (
                num,
                [BASE / "precision.md", BASE / "precision.py", BASE / "measure08b.py"],
            ),
        ],
    )
    require(
        ev.stamp(first["started_utc"])
        < ev.authored(SUPPLEMENT)
        < ev.authored(TRACING)
        < ev.authored(READER)
        < ev.authored(COORDINATES)
        < ev.authored(ATLAS)
        < ev.stamp(attempts.STOPPED)
        < ev.authored(attempts.PROBE_PLAN)
        < ev.authored(attempts.PROBE)
        < ev.stamp(num["started_utc"])
        < ev.stamp(num["ended_utc"])
        < ev.authored(c.SOURCE)
        < ev.authored(c.PROTOCOL)
        < ev.authored(C_RUN),
        "order of attempts",
    )
    base = "experiments/lrc08b/"
    for sha, names in (
        (q.PROTOCOL, BEFORE),
        (INPUTS, FIXED),
        (SUPPLEMENT, ["tracing.md"]),
        (TRACING, AFTER),
        (READER, ["figures.py", "test_explore.py"]),
        (COORDINATES, ["locations.md"]),
        (ATLAS, [*BROWSE, "locations.py", "test_locations.py"]),
        (
            attempts.PROBE_PLAN,
            ["precision.md", *[p for p in b_files() if p.startswith("stopped/")]],
        ),
        (c.SOURCE, [p for p in b_files() if p.startswith("numerics/")]),
    ):
        for name in names:
            require(
                ev.git("cat-file", "blob", sha + ":" + base + name)
                == (BASE / name).read_bytes(),
                "archived " + name,
            )
    # The only 08B code changes for 08C are the parent stream and total budget.
    for start, name, digest in (
        (
            RUN,
            "readings.py",
            "7f0c47817eb583e94b64cb1f4341cf5b254270181a732928ef06e5d50912ff94",
        ),
        (
            TRACING,
            "describe.py",
            "3cb1ed499b49269a889f3bc0c3dc5394328a16d80dacc1de7dcedc383cde3371",
        ),
    ):
        for sha in [start, c.PROTOCOL]:
            require(
                hashlib.sha256(
                    ev.git("cat-file", "blob", sha + ":" + base + name)
                ).hexdigest()
                == digest,
                "original " + name,
            )
    for sha in [ATLAS, C_RUN]:
        require(
            hashlib.sha256(
                ev.git("cat-file", "blob", sha + ":" + base + "reader.md")
            ).hexdigest()
            == "fcc049cfc3ff17c46db86c6f32d957d86537335663a8a6491ea9ea9e41aa4c8b",
            "original reader instructions",
        )
    require(
        set(
            ev.git("diff", "--name-only", c.PROTOCOL, C_RUN, "--", base)
            .decode()
            .splitlines()
        )
        == {base + "describe.py", base + "readings.py"},
        "08C adapters",
    )
    require(
        ev.git("cat-file", "blob", c.PROTOCOL + ":experiments/lrc08c/protocol.md")
        == (HERE / "protocol.md").read_bytes(),
        "08C plan",
    )
    for sha in prefix[1:]:
        require(
            not ev.git("ls-tree", sha, base + "data", "experiments/lrc08c/data"),
            "unexpected early observations",
        )


def history(rec):
    fixed = [HERE / n for n in C_FIXED + PREREQS] + [
        BASE / n for n in b_files() if n not in ("README.md", "reader.md")
    ]
    ev.history([C_RUN, ARCHIVE, RESULT], [(rec, fixed)])
    require(
        ev.stamp(rec["ended_utc"]) < ev.authored(ARCHIVE) < ev.authored(RESULT),
        "commit dates",
    )
    base = "experiments/lrc08c/"
    for sha, names in ((ARCHIVE, RAW), (RESULT, RAW + TABLES)):
        stored = (
            ev.git("ls-tree", "--name-only", sha + ":" + base + "data")
            .decode()
            .splitlines()
        )
        require(set(stored) == set(names), "archived file set")
        for name in names:
            require(
                ev.git("cat-file", "blob", sha + ":" + base + "data/" + name)
                == (DATA / name).read_bytes(),
                "archived " + name,
            )
    for sha, names in ((ARCHIVE, RAW), (RESULT, TABLES)):
        require(
            set(ev.git("diff", "--name-only", sha + "^", sha).decode().splitlines())
            == {base + "data/" + n for n in names},
            "only archived tables at " + sha,
        )


def regenerate():
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        lookback.run(tmp / "lookback.csv")
        ev.same(BASE, tmp, ["lookback.csv"])
        prior.derive(tmp / "prior")
        ev.same(HERE / "previous", tmp / "prior", prior.FILES)
        verdict = primary.calculate(DATA, tmp)
        ev.same(DATA, tmp, primary.OUTPUTS)
        describe.derive(DATA, tmp)
        ev.same(DATA, tmp, describe.FILES)
        other = audit.audit(DATA, tmp)
        require(
            locations.collect(DATA, tmp) == other["brackets"],
            "changed coordinate count",
        )
        ev.same(DATA, tmp, locations.FILES)
        require(widths.derive(DATA, tmp) == other["brackets"], "precision count")
        ev.same(DATA, tmp, widths.FILES)
        landmarks.derive(DATA, tmp / "after")
        ev.same(HERE / "after", tmp / "after", landmarks.FILES)
        order.derive(DATA, tmp / "order")
        ev.same(HERE / "order", tmp / "order", order.FILES)
        return verdict, other


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument(
        "--history", action="store_true", help="Require full original Git history"
    )
    args = cli.parse_args()
    ev.check_inventory(HERE, PRIOR)
    first, diagnostic = attempts.check()
    receipt, error = metadata()
    print(
        "LRC-08C receipts and geometry verified. Max coefficient error",
        error,
        flush=True,
    )
    if args.history:
        prehistory(first, diagnostic)
        history(receipt)
        print(
            "Verified plan, attempts, descriptive methods, raw observations and scoring history.",
            flush=True,
        )
    verdict, other = regenerate()
    print("LRC-08C", verdict["decision"], receipt["total_prompts"], "inputs")
    print("Derived files match. Independent replay", other)
