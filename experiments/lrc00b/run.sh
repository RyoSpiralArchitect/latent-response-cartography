#!/bin/sh
# LRC-00-B. Writes a new directory under runs/ and leaves the archive untouched.
# Use the pinned environment: PYTHON=/path/to/venv/bin/python sh experiments/lrc00b/run.sh [stage]
#   explore   the LRC-00 pairs on the exploration frames, then the gate and a rehearsal of the analysis
#   confirm   the confirmation pairs and frames, once: LRC00B_CONFIRM=frozen, from a clean checkout
#   smoke     8 pairs on frames that no stage uses: the mechanics only
set -eu
stage=${1:-explore}
case $stage in explore | confirm | smoke) ;; *) echo "unknown stage: $stage" >&2; exit 2 ;; esac
refuse() { echo "$1" >&2; exit 2; }

# One interpreter for the whole run, as an absolute path that keeps its environment.
python=${PYTHON:-python3}
case $python in
    /*) ;;
    */*) python=$(cd "$(dirname "$python")" && pwd)/$(basename "$python") ;;
    *) python=$(command -v "$python") || refuse "no interpreter: ${PYTHON:-python3}" ;;
esac
test -x "$python" || refuse "not an interpreter: $python"
threads=${LRC_THREADS:-16}
case $threads in *[!0-9]*) refuse "LRC_THREADS is not a number: $threads" ;; esac
export LRC_THREADS="$threads"

cd "$(dirname "$0")"
commit=$(git rev-parse HEAD)
changes=$(git status --porcelain)
dirty=$(printf '%s' "$changes" | grep -c . || true)
runs=../../runs
registered=data/explore_v06/environment.txt
installed=$("$python" -I freeze.py packages)

fetch() {
    # fetch <path under experiments/> <destination>. A clean checkout runs the files of the
    # recorded commit, whatever happens to the working tree after this point.
    if test "$dirty" = 0; then git show "$commit:experiments/$1" > "$2"; else cp "../$1" "$2"; fi
}

note() {
    # note <event> [detail ...]: one line of the attempt history, fields separated by tabs.
    printf '%s\tattempt %s' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$attempt" >> "$registry/attempts.txt"
    for field in "$@"; do printf '\t%s' "$field" >> "$registry/attempts.txt"; done
    printf '\n' >> "$registry/attempts.txt"
}

finish() {
    # The end of a confirmation start: record how far it came, then release the lock.
    status=$?
    trap - EXIT
    if test -n "$attempt"; then
        if test -e "$work/analysis.started"; then note "analysis started"; fi
        note ended "status $status during $phase"
    fi
    rmdir "$registry/lock"
    exit "$status"
}

attempt=
phase=preparation
if test "$stage" = confirm; then
    # Everything that can be checked without measuring comes before an attempt is taken.
    test "${LRC00B_CONFIRM:-}" = frozen || refuse "The confirmation stage runs once, after the code, the ID list and the analysis are committed."
    test "$dirty" = 0 || refuse "The confirmation stage needs a clean checkout: $dirty changed files."
    test "$threads" = 16 || refuse "The confirmation context stage uses 16 threads."
    "$python" -I freeze.py preflight "$registered" || refuse "This is not the registered environment ($registered), or the ID list is not the committed one."
    # The history of attempts belongs to the clone: linked worktrees share it. One start at
    # a time holds its lock, from here to the end of the run. protocol.md, step 5.
    # Physical paths throughout: the history and the attempt record name the same directory.
    registry=$(cd "$(git rev-parse --git-common-dir)" && pwd -P)/lrc00b.confirm
    mkdir -p "$registry"
    mkdir "$registry/lock" 2> /dev/null || refuse "Another confirmation start holds $registry/lock. If no such process is running, an earlier start ended without releasing it: that is an abnormal end. Remove the lock by hand, then start again with LRC00B_RERUN."
    trap finish EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM
    number=$("$python" -I freeze.py history "$registry") || exit 2
    mkdir -p "$runs/lrc00b.confirm"
    work=$(cd "$runs/lrc00b.confirm" && pwd -P)/attempt-$number
    mkdir "$work" || exit 2
    attempt=$number
    reason=$(printf '%s' "${LRC00B_RERUN:-first start}" | tr '\t\n' '  ')
    note started "commit $commit" "directory $work" "reason: $reason"
else
    mkdir -p "$runs"
    work=$(mktemp -d "$runs/lrc00b.XXXXXXXX")
    work=$(cd "$work" && pwd -P)
fi
printf 'Output directory: %s\n' "$work"

mkdir -p "$runs/weights" "$work/lrc00"
weights=$(cd "$runs/weights" && pwd)/143000.safetensors
if ! test -f "$weights"; then
    curl -fLsS --retry 2 -o "$weights.part" "https://huggingface.co/EleutherAI/pythia-70m/resolve/step143000/model.safetensors?download=true"
    mv "$weights.part" "$weights"
fi
for f in accept.py analyze.py context.py freeze.py gate.py selftest.py solo.py confirm_ids.csv; do fetch "lrc00b/$f" "$work/$f"; done
fetch "lrc00b/$registered" "$work/registered_environment.txt"
for f in pilot.py swap.py hashes.txt; do fetch "lrc00/$f" "$work/$f"; done
for f in double.csv swap.csv 143000_paired.csv pc_test.csv prefix.csv; do fetch "lrc00/data/$f" "$work/lrc00/$f"; done
cd "$work"
if test -n "$attempt"; then "$python" -I freeze.py record "$attempt" "$commit" "$registry"; fi
ln -s "$weights" 143000.safetensors
printf '%s\n' "$installed" > environment.txt

step() {
    # step <name> <output file> <command ...>: the name goes to the attempt history. The
    # command's messages are kept next to its output and shown if it fails.
    phase=$1
    output=$2
    shift 2
    if test -n "$attempt"; then note "stage $phase"; fi
    "$@" > "$output" 2> "$output.err" || {
        status=$?
        cat "$output" "$output.err" >&2
        return "$status"
    }
}

export LRC_COMMIT="$commit" LRC_DIRTY="$dirty"
step "the judgement checks" selftest.txt "$python" -I selftest.py
# The loader checks the checkpoint hash. First confirm this machine reproduces the archived endpoints.
# swap.py runs as archived, with pilot.py's three threads, and so does the solo stage.
# The context stage uses 16 threads. The solo stage ends the run if its FP64 check fails.
step "the archived endpoints" doublelog "$python" -I swap.py --double
step acceptance accept.txt "$python" -I accept.py
cat accept.txt
step "the solo stage" sololog "$python" -I solo.py --stage "$stage"
step "the context stage" contextlog "$python" -I context.py --stage "$stage"
if test "$stage" != confirm; then
    status=0
    step "the gate" gate.txt "$python" -I gate.py "$stage" || status=$?
    # The gate is the exploration stopping rule. After a stop the analysis is not rehearsed.
    if test "$status" != 0 && test "$stage" = explore; then exit "$status"; fi
    cat gate.txt
fi
# analyze.py writes and prints nothing unless the tables are the registered panel. Once it
# has accepted the confirmation tables, they are never measured again.
step "the analysis" analysis.txt "$python" -I analyze.py "$stage"
cat analysis.txt
