#!/bin/bash
# The Qwen4 forms that are still off, on the Mac mini under benchmarks/steady.md. See README.md beside this file.
# In modules/apple-m5-pro/qwen4/compute of a clean worktree: turn.sh build | tests | blocks | prime | passes
# OUT is one new folder for all of them.
set -uo pipefail
: "${OUT:?}"; mkdir -p "$OUT"; here=$(cd "$(dirname "$0")" && pwd); began=$(date +%s)
model=${MODEL:-/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
texts=${TEXTS:-$HOME/lwie-speculation-results/sequences.txt}
long=${LONG:-$HOME/lwie-prompt-results/turn-1/long.txt}
more=${MORE:-$HOME/lwie-long-results/texts/32k/sequences.txt}
[ -f "$model" ] && [ -f "$more" ] && [ -f "$texts" ] && [ -f "$long" ] || { echo "the model or a text is missing"; exit 1; }
export PYTHONPATH=${STEADY:-$(git rev-parse --show-toplevel)}/benchmarks
note() { echo "$(( $(date +%s) - began )) s: $*" | tee -a "$OUT/turn.log"; sysctl -n vm.swapusage >> "$OUT/turn.log"; }
# A refused process runs once more, under another label. Both stay.
run() {
    label=$1; shift
    for label in "$label" "$label-again"; do
        python3 -B -m tools.steady run "$OUT" "$label" -- "$@" > "$OUT/$label.tsv" 2> "$OUT/$label.err" && { note "$label"; return; }
        note "$label not accepted or failed"
    done
}
# Judges each interval that the program marks. If one was refused, the process runs once more. Both stay.
marked() {
    label=$1; shift
    for label in "$label" "$label-again"; do
        python3 -B "$here/marks.py" "$OUT" "$label" "$@"; status=$?; note "$label ended with $status"
        [ $status = 0 ] && return
    done
}
note "$1 $(git log -1 --format=%h)"
case $1 in
build)
    # Uses no GPU.
    cargo test --release --locked --no-run --lib --test recurrent --test expert_step --test verify --test choice && cargo build --release --locked --example verify_pass --example long_context --example plain_step; status=$?
    df -h "$HOME" | tail -1; note build; exit $status ;;
tests)
    # A failure ends the turn: no time counts before these pass.
    cargo test --release --locked --lib --test recurrent --test expert_step --test verify --test choice -- --nocapture --test-threads=1 > "$OUT/tests.log" 2>&1; status=$?
    grep -E "^test result|FAILED|panicked" "$OUT/tests.log"
    [ $status = 0 ] && cargo build --release --locked --quiet --example verify_pass --example long_context --example plain_step; status=$?
    note tests; exit $status ;;
passes)
    for line in 0 1 2; do run "undecided-$line" target/release/examples/verify_pass "$model" undecided "$texts" --line $line --rows 1,4,16; done
    for name in undecided-0 undecided-1 undecided-2; do echo "## $name"; cat "$OUT/$name.tsv"; done ;;
blocks)
    # Issue 258. One text of 131,072 tokens: the long one and then the start of another.
    { tr -d '\n' < "$long"; printf ' '; head -1 "$more"; } | cut -d ' ' -f 1-131072 > "$OUT/text.txt"
    [ "$(wc -w < "$OUT/text.txt")" -ge 129360 ] || { echo "the text is too short"; exit 1; }
    marked blocks target/release/examples/long_context "$model" "$OUT/text.txt" --scorings --at 8000,32000,97000,129000 --rows 1,2,4,8 --passes 24 ;;
prime)
    for arm in 64 0; do marked "prime-$arm" target/release/examples/plain_step "$model" prime "$long" --cold --from 99000 --steps 256 --prime $arm; done ;;
*) echo "Unknown part $1"; exit 1 ;;
esac
