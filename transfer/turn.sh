#!/bin/bash
# The Mac turn of issue 97 with the head in its two parts. Usage: turn.sh PART. Parts, in order:
#   build    8 min, may run while nobody measures: both trees
#   test     4 min  device tests of the head, the draft and the engine
#   pass     8 min  whole passes at every size, the joined engine (base) and this one in turns
#   draft    4 min  the draft's run in both trees, in turns
#   skip     8 min  the head alone on recorded rows, with other kernels tried
set -euo pipefail
repo=/Users/diego/code/lwie
base=$HOME/lwie-head-base new=$HOME/lwie-head-parts out=$HOME/lwie-token-selection-results/parts
model=/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
draft=$repo/.build/qwen4-drafts-evidence/incoai
texts=$repo/.build/qwen4-fidelity-evidence/texts
sequences=$HOME/lwie-speculation-results/sequences.txt
long=$repo/.build/issue-48/long
crate=modules/apple-m5-pro/qwen4/compute
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
state() { date -u +%H:%M:%S; sysctl vm.swapusage; df -g "$HOME" | tail -1; pmset -g therm | tail -3; }
if [ "$1" != build ] && pgrep -xl 'splash|lwied'; then echo 'Stop Splash and lwied first'; exit 1; fi
state | tee -a "$out/state.txt"
example() { local tree=$1; shift; (cd "$tree/$crate" && cargo run --release --locked --quiet --example "$@"); }
case "$1" in
build)
    git -C "$repo" fetch -q origin '+refs/heads/*:refs/remotes/origin/*'
    git -C "$repo" fetch -q "$here/parts.bundle" '+refs/heads/head-base:refs/heads/head-base' '+refs/heads/head-parts:refs/heads/head-parts'
    for pair in "$base head-base" "$new head-parts"; do
        read -r tree name <<< "$pair"
        if [ -d "$tree" ]; then git -C "$tree" checkout -q --detach "$name"; else git -C "$repo" worktree add -q --detach "$tree" "$name"; fi
        git -C "$tree" log -1 --format="$name %H"
        (cd "$tree/$crate" && cargo build --release --locked --example verify_pass --example draft)
    done
    (cd "$new/$crate" && cargo build --release --locked --example skip_time && cargo test --release --locked --test head_parts --test output --test engine --test draft_run --test verify --test speculation_device --test long --test prompt --test prefix --no-run)
    ;;
test)
    cd "$new/$crate"
    cargo test --release --locked --no-fail-fast --test head_parts --test output --test engine --test draft_run --test verify --test speculation_device --test long --test prompt --test prefix -- --nocapture --test-threads=1 > "$out/test.log" 2>&1 || true
    grep -E '^test result|FAILED|panicked' "$out/test.log"
    ;;
pass)
    # base, new, new, base, so that a drift of the machine weighs on both.
    for run in base-1 new-1 new-2 base-2; do
        tree=$base; [ "${run%-*}" = new ] && tree=$new
        example "$tree" verify_pass -- "$model" rows "$sequences" > "$out/pass-$run.txt" 2> "$out/pass-$run.err"
    done
    state | tail -3
    ;;
draft)
    CAPTURES=${CAPTURES:-$repo/.build/qwen4-fidelity-evidence/run-1}
    for run in base-1 new-1 new-2 base-2; do
        tree=$base; [ "${run%-*}" = new ] && tree=$new
        example "$tree" draft -- time "$model" "$draft" "$texts" "$CAPTURES" > "$out/draft-$run.tsv" 2> "$out/draft-$run.err"
    done
    ;;
skip)
    example "$new" skip_time -- "$model" "$long"/{code-1,prose-1,code-2,prose-2} > "$out/skip.tsv" 2> "$out/skip.err"
    ;;
*) echo "Unknown part $1"; exit 1 ;;
esac
state | tee -a "$out/state.txt"
