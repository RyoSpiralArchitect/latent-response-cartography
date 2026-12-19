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
changes=$(git status --porcelain)
dirty=$(printf '%s' "$changes" | grep -c . || true)
runs=../../runs
installed=$("$python" -I -c "import importlib.metadata as m; print(chr(10).join(sorted(d.metadata['Name'] + '==' + d.version for d in m.distributions())))")

fetch() {
    # fetch <path under experiments/> <destination>. A clean checkout runs the files of the
    # recorded commit, whatever happens to the working tree after this point.
    if test "$dirty" = 0; then git show "$commit:experiments/$1" > "$2"; else cp "../$1" "$2"; fi
}

refuse() { echo "$1" >&2; exit 2; }

if test "$stage" = confirm; then
    # Everything that can be checked without measuring comes before the attempt is taken.
    test "${LRC00B_CONFIRM:-}" = frozen || refuse "The confirmation stage runs once, after the code, the ID list and the analysis are committed."
    test "$dirty" = 0 || refuse "The confirmation stage needs a clean checkout: $dirty changed files."
    test "${LRC_THREADS:-16}" = 16 || refuse "The confirmation context stage uses 16 threads."
    test "$installed" = "$(git show "$commit:experiments/lrc00b/data/explore_v06/environment.txt")" || refuse "The installed packages differ from the registered environment (data/explore_v06/environment.txt)."
    # One attempt per clone. protocol.md, step 5, lists when another may start.
    home=$runs/lrc00b.confirm
    if test -d "$home" && test -z "${LRC00B_RERUN:-}"; then
        cat "$home/attempts.txt" >&2 || true
        refuse "The confirmation stage has already been started here. Set LRC00B_RERUN to the reason only if protocol.md, step 5, allows another attempt."
    fi
    mkdir -p "$home"
    n=1
    while test -e "$home/attempt-$n"; do
        if test -s "$home/attempt-$n/analysis.txt"; then
            refuse "Attempt $n reached the analysis. The confirmation pairs and frames are not measured again."
        fi
        n=$((n + 1))
    done
    work=$home/attempt-$n
    mkdir "$work" || refuse "Another start took attempt $n."
    printf '%s\tattempt %s\tcommit %s\treason: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$n" "$commit" "${LRC00B_RERUN:-first start}" >> "$home/attempts.txt"
    printf 'attempt %s\ncommit %s\n' "$n" "$commit" > "$work/attempt.txt"
else
    mkdir -p "$runs"
    work=$(mktemp -d "$runs/lrc00b.XXXXXXXX")
fi
printf 'Output directory: %s/%s\n' "$PWD" "$work"

mkdir -p "$runs/weights" "$work/lrc00"
weights=$(cd "$runs/weights" && pwd)/143000.safetensors
if ! test -f "$weights"; then
    curl -fLsS --retry 2 -o "$weights.part" "https://huggingface.co/EleutherAI/pythia-70m/resolve/step143000/model.safetensors?download=true"
    mv "$weights.part" "$weights"
fi
for f in accept.py analyze.py context.py freeze.py gate.py selftest.py solo.py confirm_ids.csv; do fetch "lrc00b/$f" "$work/$f"; done
for f in pilot.py swap.py hashes.txt; do fetch "lrc00/$f" "$work/$f"; done
for f in double.csv swap.csv 143000_paired.csv pc_test.csv prefix.csv; do fetch "lrc00/data/$f" "$work/lrc00/$f"; done
ln -s "$weights" "$work/143000.safetensors"
cd "$work"
printf '%s\n' "$installed" > environment.txt
"$python" -I selftest.py
# The loader checks the checkpoint hash. First confirm this machine reproduces the archived endpoints.
# swap.py runs as archived, with pilot.py's three threads, and so does the solo stage.
# The context stage uses 16 threads. The solo stage ends the run if its FP64 check fails.
"$python" -I swap.py --double > doublelog
"$python" -I accept.py > accept.txt || { cat accept.txt; exit 1; }
cat accept.txt
LRC_COMMIT=$commit LRC_DIRTY=$dirty "$python" -I solo.py --stage "$stage" > sololog
LRC_COMMIT=$commit LRC_DIRTY=$dirty "$python" -I context.py --stage "$stage" > contextlog
if test "$stage" != confirm; then
    status=0
    "$python" -I gate.py "$stage" > gate.txt || status=$?
    cat gate.txt
    # The gate is the exploration stopping rule. After a stop the analysis is not rehearsed.
    if test "$status" != 0 && test "$stage" = explore; then exit "$status"; fi
fi
# analyze.py prints nothing unless the tables are the registered panel.
"$python" -I analyze.py "$stage" > analysis.txt
cat analysis.txt
