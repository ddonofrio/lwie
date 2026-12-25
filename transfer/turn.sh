#!/bin/bash
# The Mac turn of issues 97 and 141. Usage: turn.sh build | skip | draft | replies [NAME ARGUMENTS...]
#   build     both trees, about 5 minutes
#   skip     15 min   issue 97: tests, then skip_time twice
#   draft     4 min   issue 141: device test of the draft, then its times
#   replies  12 min   issue 141: 1x4 (with the list) against 1x4l (Splash's ranges), twice
set -euo pipefail
repo=/Users/diego/code/lwie
skip=$HOME/lwie-skip list=$HOME/lwie-draft-list out=$HOME/lwie-token-selection-results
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
case "$1" in
build)
    git -C "$repo" fetch -q origin claude/project-thread-nv0kn9 main
    git -C "$repo" fetch -q "$here/selection.bundle" skip-trial draft-list
    for pair in "$skip skip-trial" "$list draft-list"; do
        read -r tree name <<< "$pair"
        commit=$(git bundle list-heads "$here/selection.bundle" "refs/heads/$name" | cut -d' ' -f1)
        [ -d "$tree" ] || git -C "$repo" worktree add -q --detach "$tree" "$commit"
        git -C "$tree" log -1 --format="$name %H"
    done
    (cd "$skip/$crate" && cargo build --release --locked --example skip_time && cargo test --release --locked --test skip --test output --no-run)
    (cd "$list/$crate" && cargo build --release --locked --example draft --example speculate && cargo test --release --locked --test draft_run --test speculation_device --no-run)
    ;;
skip)
    cd "$skip/$crate"
    cargo test --release --locked --test skip --test output -- --nocapture 2>&1 | tee "$out/skip-test.log"
    for run in 1 2; do
        cargo run --release --locked --quiet --example skip_time -- "$model" "$long"/{code-1,prose-1,code-2,prose-2} > "$out/skip-$run.tsv" 2> "$out/skip-$run.err"
    done
    ;;
draft)
    : "${CAPTURES:?the folder that holds NAME/captures.f32 for each text}"
    cd "$list/$crate"
    cargo test --release --locked --test draft_run --test speculation_device -- --nocapture --test-threads=1 2>&1 | tee "$out/draft-test.log"
    cargo run --release --locked --quiet --example draft -- time "$model" "$draft" "$texts" "$CAPTURES" 2>&1 | tee "$out/draft-time.tsv"
    ;;
replies)
    cd "$list/$crate"
    run() { # NAME OPTIONS...
        local name=$1; shift
        cargo run --release --locked --quiet --example speculate -- "$model" "$draft" "$sequences" 1024 \
            --prompts 49,38,42,43 --stops 248044,248046 --arms 1x4,1x4l "$@" > "$out/$name.jsonl" 2> "$out/$name.log"
        python3 "$here/cycles.py" "$out/$name.jsonl"
    }
    run greedy --temperature 0 --visits 2
    run sampled --visits 6
    ;;
esac
state | tee -a "$out/state.txt"
