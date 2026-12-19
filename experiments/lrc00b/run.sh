#!/bin/sh
# LRC-00-B. Writes a new directory under runs/ and leaves the archive untouched.
# Use the pinned environment: PYTHON=/path/to/venv/bin/python sh experiments/lrc00b/run.sh [stage]
#   explore   the LRC-00 pairs on the exploration frames, then the gate and a rehearsal of the analysis
#   confirm   the confirmation pairs and frames, once: LRC00B_CONFIRM=frozen, from a clean checkout
#   smoke     8 pairs on frames that no stage uses: the mechanics only
set -eu
stage=${1:-explore}
case $stage in explore | confirm | smoke) ;; *) echo "unknown stage: $stage" >&2; exit 2 ;; esac
cd "$(dirname "$0")"
python=${PYTHON:-python3}
commit=$(git rev-parse HEAD)
dirty=$(git status --porcelain | wc -l | tr -d ' ')
if test "$stage" = confirm; then
    test "${LRC00B_CONFIRM:-}" = frozen || { echo "The confirmation stage runs once, after the code, the ID list and the analysis are committed." >&2; exit 2; }
    test "$dirty" = 0 || { echo "The confirmation stage needs a clean checkout: $dirty changed files." >&2; exit 2; }
fi
mkdir -p ../../runs/weights
weights=$(cd ../../runs/weights && pwd)/143000.safetensors
if ! test -f "$weights"; then
    curl -fLsS --retry 2 -o "$weights.part" "https://huggingface.co/EleutherAI/pythia-70m/resolve/step143000/model.safetensors?download=true"
    mv "$weights.part" "$weights"
fi
work=$(mktemp -d "../../runs/lrc00b.XXXXXXXX")
printf 'Output directory: %s/%s\n' "$PWD" "$work"
cp ./*.py confirm_ids.csv ../lrc00/pilot.py ../lrc00/swap.py ../lrc00/hashes.txt "$work/"
mkdir "$work/lrc00"
cp ../lrc00/data/double.csv ../lrc00/data/swap.csv ../lrc00/data/143000_paired.csv ../lrc00/data/pc_test.csv ../lrc00/data/prefix.csv "$work/lrc00/"
ln -s "$weights" "$work/143000.safetensors"
cd "$work"
"$python" -I -c "import importlib.metadata as m; print(chr(10).join(sorted(d.metadata['Name'] + '==' + d.version for d in m.distributions())))" > environment.txt
"$python" -I selftest.py
# The loader checks the checkpoint hash. First confirm this machine reproduces the archived endpoints.
# swap.py runs as archived, with pilot.py's three threads, and so does the solo stage.
# The context stage uses 16 threads unless LRC_THREADS is set.
"$python" -I swap.py --double > doublelog
"$python" -I accept.py > accept.txt || { cat accept.txt; exit 1; }
cat accept.txt
LRC_COMMIT=$commit LRC_DIRTY=$dirty "$python" -I solo.py --stage "$stage" > sololog
LRC_COMMIT=$commit LRC_DIRTY=$dirty "$python" -I context.py --stage "$stage" > contextlog
if test "$stage" != confirm; then
    "$python" -I gate.py "$stage" > gate.txt
    cat gate.txt
fi
"$python" -I analyze.py "$stage" > analysis.txt
cat analysis.txt
