"""Falsification checks for the offline reader, independent of trained weights."""

import copy
import hashlib
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze
from analyze import heads, base

HERE = Path(__file__).resolve().parent


class Integrity(unittest.TestCase):
    def test_scorer_in_a_fresh_interpreter(self):
        # The older LRC-02X directory also contains an analyze.py.
        exe = """import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
import verify
assert Path(verify.analyze.__file__).resolve()==Path.cwd()/"analyze.py"
assert verify.analyze.heads.INPUTS==verify.heads.INPUTS
"""
        subprocess.run([sys.executable, "-I", "-c", exe], cwd=HERE, check=True)

    def test_prefix_and_complete_hashes(self):
        prefix = b"h\n" + b"row\n" * heads.SIZE["near"]
        raw = prefix + b"other\n"
        meta = dict(
            experiment="LRC-03H",
            inputs_sha256=heads.INPUTS,
            panels=[heads.spans.PLAN, heads.matched.PLAN],
            step=143000,
            rows=heads.ROWS,
            seed=heads.SEED,
            max_allowed_logit_error=1e-8,
            source_sha256=heads.LIBRARY,
            attention_softmax="float32",
            precision_control="float64",
            weights_sha256=base.MODEL,
            tokenizer_sha256=base.TOKENIZER,
            lock_sha256=base.LOCK,
            device="cpu",
            threads=8,
            dtype="float64",
            readouts_sha256=hashlib.sha256(raw).hexdigest(),
            development_sha256=hashlib.sha256(prefix).hexdigest(),
            started_utc=1,
            selected_utc=2,
            ended_utc=3,
        )
        with tempfile.TemporaryDirectory() as d:
            src = Path(d)
            (src / "readouts.csv").write_bytes(raw)
            self.assertEqual("".join(analyze.lines(src, meta)).encode(), raw)
            for k, value in (
                ("development_sha256", "0" * 64),
                ("readouts_sha256", "0" * 64),
                ("seed", 0),
                ("attention_softmax", "float64"),
                ("selected_utc", 4),
                ("rows", 42239),
            ):
                with self.subTest(field=k), self.assertRaises(ValueError):
                    list(analyze.lines(src, dict(meta, **{k: value})))

    def test_controls(self):
        ident = ("far", 0, "tag", 1)
        fields = dict(zip(("panel", "frame", "tag", "state"), ident, strict=True))
        meta = dict(
            direct_checks=[dict(**fields, mode="clean", max_abs_logit_error=0)],
            control_checks=[
                dict(
                    **fields,
                    all_positions_error=0,
                    source_all_error=0,
                    normalizer_clean_max=0,
                    normalizer_h_max=0,
                )
            ],
        )

        meta["control_checks"].append(dict(meta["control_checks"][0], frame=1))

        def check(data):
            analyze.controls(data, {ident, ("far", 1, "tag", 1)}, {(*ident, "clean")})

        check(meta)
        for group, field in (
            ("direct_checks", "max_abs_logit_error"),
            ("control_checks", "all_positions_error"),
            ("control_checks", "source_all_error"),
        ):
            for n in (0, 1, 2):
                bad = copy.deepcopy(meta)
                index = 1 if field == "source_all_error" else 0
                if n == 0:
                    bad[group].pop(index)
                elif n == 1:
                    bad[group][index][field] = 1e-7
                else:
                    bad[group].append(bad[group][index])
                with self.subTest(field=field, n=n), self.assertRaises(ValueError):
                    check(bad)

    def test_forbidden_values(self):
        row = {}
        for m in analyze.contrast.MODES:
            present = m in heads.stages("near")
            row[m + "_lo"] = "0.2" if present else ""
            row[m + "_top"] = "100" if present else ""
            row[m + "_js"] = "0.01" if m in analyze.WITH_JS else ""
        analyze.fields("near", row, 217, 222)
        for k, v in (
            ("h2_lo", "NaN"),
            ("h5_top", "50304"),
            ("key_k_top", "0"),
            ("clean_js", "3.7"),
            ("h3_js", "-1"),
        ):
            with self.subTest(field=k), self.assertRaises(ValueError):
                analyze.fields("near", dict(row, **{k: v}), 217, 222)


if __name__ == "__main__":
    unittest.main()
