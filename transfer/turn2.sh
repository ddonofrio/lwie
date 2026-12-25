#!/bin/bash
# The second Mac turn of issue 97, with the head in its two parts on main 0.39.0-alpha.
# Usage: turn2.sh PART, from a folder that also has parts.bundle. Parts, in order:
#   build    8 min, may run while nobody measures
#   test     4 min  device tests of the head, the draft and the engine
#   score    5 min  fidelity at 1 and 8 rows, and the footprint of the engine
#   skip     8 min  the head alone on recorded rows, with other kernels tried
set -euo pipefail
repo=/Users/diego/code/lwie
tree=$HOME/lwie-head-parts out=$HOME/lwie-token-selection-results/parts-2
model=/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
long=$repo/.build/issue-48/long
own=$tree/benchmarks/results/qwen4-splash-baseline/reference
reference=$repo/.build/qwen4-fidelity-evidence/run-4
python=${PYTHON:-$HOME/lwie-comparison-tools/bin/python3}
crate=$tree/modules/apple-m5-pro/qwen4/compute
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
state() { date -u +%H:%M:%S; sysctl vm.swapusage; df -g "$HOME" | tail -1; pmset -g therm | tail -3; }
if [ "$1" != build ] && pgrep -xl 'splash|lwied'; then echo 'Splash or lwied runs: ask its thread, stop nothing'; exit 1; fi
tests=(--test head_parts --test output --test engine --test draft_run --test verify --test speculation_device --test prompt --test prefix)
state | tee -a "$out/state.txt"
case "$1" in
build)
    git -C "$repo" fetch -q origin '+refs/heads/*:refs/remotes/origin/*'
    git -C "$repo" fetch -q "$here/parts.bundle" '+refs/heads/head-parts:refs/heads/head-parts'
    if [ -d "$tree" ]; then git -C "$tree" checkout -q --detach head-parts; else git -C "$repo" worktree add -q --detach "$tree" head-parts; fi
    git -C "$tree" log -1 --format='head-parts %H'
    cd "$crate"
    cargo build --release --locked --example plain_step --example skip_time
    cargo test --release --locked "${tests[@]}" --no-run
    ls -d "$python" "$reference" "$own/own.json" "$own/sequences.txt" "$long"/{code-1,prose-1,code-2,prose-2}
    ;;
test)
    cd "$crate"
    cargo test --release --locked --no-fail-fast "${tests[@]}" -- --nocapture --test-threads=1 > "$out/test.log" 2>&1 || true
    grep -E '^test result|FAILED|panicked' "$out/test.log"
    ;;
score)
    cd "$crate"
    for rows in 1 8; do
        [ "$(df -g "$out" | awk 'NR==2{print $4}')" -ge 12 ] || { echo 'Less than 12 GiB free'; exit 1; }
        dump=$out/score-$rows
        cargo run --release --locked --quiet --example plain_step -- "$model" score "$own/sequences.txt" "$dump" --prompts 49,38,42,43 --rows $rows > "$out/score-$rows.txt" 2> "$out/score-$rows.err"
        "$python" "$tree/benchmarks/fidelity.py" compare "$reference" "$dump" --own "$own/own.json" > "$out/score-$rows.json" || echo "$rows rows: the comparison ended with $?"
        # This script made the dump, of several GB.
        rm -r "$dump"
        grep Footprint "$out/score-$rows.err"
    done
    ;;
skip)
    cd "$crate"
    cargo run --release --locked --quiet --example skip_time -- "$model" "$long"/{code-1,prose-1,code-2,prose-2} > "$out/skip.tsv" 2> "$out/skip.err"
    ;;
*) echo "Unknown part $1"; exit 1 ;;
esac
state | tee -a "$out/state.txt"
