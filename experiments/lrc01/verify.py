"""Check frozen records and re-create all derived tables offline."""

import csv
import hashlib
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from archive import HERE, analyze
from diagnostics import audit
from panel_analysis import require, score


def verify():
    with tempfile.TemporaryDirectory() as tmp:
        data = HERE / "data"
        raw = data / "panel"
        src = json.loads((raw / "run.json").read_text())
        require(
            src["local_head"] == "fe7e762c052527bf93d352a8913f7fb27af18133",
            "unexpected run",
        )
        require(
            src["panel_sha256"]
            == "e0ed48a58a79d3a2997bf520690380c9074ff7f2ca20cbd349da9870b90cf23c",
            "panel pin",
        )
        require(
            src["readouts_sha256"]
            == "a3d5ea8e30956fd8a89d2b242254fade9d16b4232230db098612ce08d100bef0",
            "raw readouts pin",
        )
        for name, pin in {
            "prefix.csv": "4d71a5d29953250982eb234956f2057e5456b134f68f44425fcfeefe1e0a1285",
            "tokens.json": "f61a625905cb58e49879954bb40e68090151559a2265285b798a95621603f4e0",
        }.items():
            require(
                hashlib.sha256((data / "byte" / name).read_bytes()).hexdigest() == pin,
                name,
            )
        out = Path(tmp)
        analyze(out / "archive")
        summary = score(raw, out / "panel")
        audit(out / "posthoc")
        for p in out.glob("*/*"):
            require(
                p.read_bytes() == (data / p.relative_to(out)).read_bytes(),
                str(p.relative_to(out)),
            )
        with (out / "archive/frames.csv").open() as f:
            rows = list(csv.DictReader(f))
        k = next(r for r in rows if r["family"] == "K3" and r["sample"] == "2")
        require(
            [int(k[c]) for c in ["n", "difference", "raw", "both_negative", "relative"]]
            == [512, 366, 1, 507, 173],
            "anchor counts",
        )
        require(
            [round(float(k[c]), 2) for c in ["med_abs_mid", "med_abs_mid_D"]]
            == [676.36, 7.48],
            "anchor medians",
        )
        print(
            "LRC-01A and 01P archived tables reproduced. Primary block count:",
            summary["primary"]["blocks"],
        )


if __name__ == "__main__":
    verify()
