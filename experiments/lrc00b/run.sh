#!/bin/sh
# LRC-00-B exploration stage. Writes a new directory under runs/ and leaves the archive untouched.
# Use the pinned environment: PYTHON=/path/to/venv/bin/python sh experiments/lrc00b/run.sh
set -eu
cd "$(dirname "$0")"
python=${PYTHON:-python3}
mkdir -p ../../runs/weights
weights=$(cd ../../runs/weights && pwd)/143000.safetensors
if ! test -f "$weights"; then
    curl -fLsS --retry 2 -o "$weights.part" "https://huggingface.co/EleutherAI/pythia-70m/resolve/step143000/model.safetensors?download=true"
    mv "$weights.part" "$weights"
fi
commit=$(git rev-parse HEAD)
dirty=$(git status --porcelain | wc -l | tr -d ' ')
work=$(mktemp -d "../../runs/lrc00b.XXXXXXXX")
printf 'Output directory: %s/%s\n' "$PWD" "$work"
cp ./*.py ../lrc00/pilot.py ../lrc00/swap.py ../lrc00/hashes.txt "$work/"
mkdir "$work/lrc00"
cp ../lrc00/data/double.csv ../lrc00/data/143000_paired.csv ../lrc00/data/pc_test.csv ../lrc00/data/prefix.csv "$work/lrc00/"
ln -s "$weights" "$work/143000.safetensors"
cd "$work"
"$python" -I -c "import importlib.metadata as m; print(chr(10).join(sorted(d.metadata['Name'] + '==' + d.version for d in m.distributions())))" > environment.txt
# The loader checks the checkpoint hash. First confirm this machine reproduces the archived endpoints.
# swap.py runs as archived, with pilot.py's three threads. The context stage uses 16 unless LRC_THREADS is set.
"$python" -I swap.py --double > doublelog
"$python" -I accept.py > accept.txt || { cat accept.txt; exit 1; }
cat accept.txt
LRC_COMMIT=$commit LRC_DIRTY=$dirty "$python" -I context.py --stage explore > contextlog
"$python" -I gate.py explore > gate.txt
cat gate.txt
