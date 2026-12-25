#!/bin/bash
# The Mac turn of PR 96 (issue 141), up to 10 minutes. Usage: turn.sh build | test | draft | pairs
#   build   4 min  the tree at COMMIT, c66b1d9c by default
#   test    1 min  device tests of the draft and the loop
#   draft   1 min  the draft's times, with the first range of 32,768 IDs
#   pairs   3 min  replies with the list and with the ranges, sampled, only if time is left
set -euo pipefail
repo=/Users/diego/code/lwie tree=$HOME/lwie-pr96 out=$HOME/lwie-token-selection-results/pr96
model=/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
draft=$repo/.build/qwen4-drafts-evidence/incoai texts=$repo/.build/qwen4-fidelity-evidence/texts
commit=${COMMIT:-c66b1d9c9f6e9b2785ab537dace344ae9b902531}
crate=$tree/modules/apple-m5-pro/qwen4/compute
mkdir -p "$out"
if [ "$1" != build ] && pgrep -xl 'splash|lwied'; then echo 'Stop Splash and lwied first'; exit 1; fi
{ date -u +%H:%M:%S; sysctl vm.swapusage; pmset -g therm | tail -3; } | tee -a "$out/state.txt"
case "$1" in
build)
    git -C "$repo" fetch -q origin claude/project-thread-agzyov
    if [ -d "$tree" ]; then git -C "$tree" checkout -q --detach "$commit"; else git -C "$repo" worktree add -q --detach "$tree" "$commit"; fi
    git -C "$tree" log -1 --format='%H %s'
    cd "$crate"
    cargo build --release --locked --example draft --example speculate
    cargo test --release --locked --test draft --test draft_run --test speculation_device --no-run
    ;;
test)
    cd "$crate"
    status=0
    cargo test --release --locked --no-fail-fast --test draft --test draft_run --test speculation_device -- --nocapture --test-threads=1 > "$out/test.log" 2>&1 || status=$?
    grep -E '^test |^test result|panicked' "$out/test.log"; exit $status
    ;;
draft)
    : "${CAPTURES:?the folder that holds NAME/captures.f32 for each text}"
    cd "$crate"
    cargo run --release --locked --quiet --example draft -- time "$model" "$draft" "$texts" "$CAPTURES" > "$out/draft-time.tsv" 2> "$out/draft-time.err"
    cat "$out/draft-time.tsv"
    ;;
pairs)
    SEQUENCES=${SEQUENCES:-$HOME/lwie-speculation-results/sequences.txt}
    here=$(cd "$(dirname "$0")" && pwd)
    cd "$crate"
    cargo run --release --locked --quiet --example speculate -- "$model" "$draft" "$SEQUENCES" 1024 \
        --prompts 49,38,42,43 --stops 248044,248046 --arms 1x4k,1x4l --visits "${VISITS:-2}" > "$out/pairs.jsonl" 2> "$out/pairs.log"
    python3 "$here/cycles.py" "$out/pairs.jsonl"
    ;;
esac
