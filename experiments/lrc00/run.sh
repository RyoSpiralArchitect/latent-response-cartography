#!/bin/sh
set -eu
cd "$(dirname "$0")"
# Keep the checked-in evidence untouched, including on partial failures.
mkdir -p ../../runs
work=$(mktemp -d "../../runs/lrc00.XXXXXXXX")
printf 'Output directory: %s/%s\n' "$PWD" "$work"
cp ./*.py hashes.txt "$work/"
cd "$work"
export MPLCONFIGDIR="$(pwd)/.mpl"
for step in 0 1000 8000 32000 143000; do
    if ! test -f "$step.safetensors"; then
        curl -fLsS --retry 2 -o "$step.part" "https://huggingface.co/EleutherAI/pythia-70m/resolve/step$step/model.safetensors?download=true"
        mv "$step.part" "$step.safetensors"
    fi
    python3 -I pilot.py "$step"
done
python3 -I pc_test.py
python3 -I prefix.py
python3 -I swap.py > swaplog
python3 -I swap.py --double > doublelog
python3 -I analyze.py
python3 -I pc_summary.py
python3 -I swap_summary.py
python3 -I audit.py > audit.txt
cat audit.txt
python3 -I figure.py
