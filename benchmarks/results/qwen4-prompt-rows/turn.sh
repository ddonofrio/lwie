#!/bin/bash
# New prompts and their experts, under benchmarks/steady.md.
# In modules/apple-m5-pro/qwen4/compute of a clean worktree. Needs MODEL, LONG and OUT (new folder).
# turn.sh tests | cold | lead | experts | warm
set -uo pipefail
: "${MODEL:?}" "${LONG:?}" "${OUT:?}"
mkdir -p "$OUT"
export PYTHONPATH=$(git rev-parse --show-toplevel)/benchmarks
S=target/release/examples/plain_step
# A refused process runs once more, under another label. Both stay.
run() {
    local label=$1; shift
    for label in "$label" "$label-again"; do
        python3 -m tools.steady run "$OUT" "$label" -- /usr/bin/time -l "$@" > "$OUT/$label.tsv" 2> "$OUT/$label.err" && return
        echo "$label not accepted"
    done
}
turned() { echo "$1" | tr , '\n' | tail -r | paste -sd , -; }
# Every arm has visits in mirrored order after one that is left out.
times() {
    local label=$1 arms=$2 n order; shift 2
    for n in 1 2 3 4; do
        if ((n % 2)); then order=$arms; else order=$(turned "$arms"); fi
        run "$label-$n" $S "$MODEL" prompt "$LONG" --visits 2 --arms "$order" "$@"
    done
}
sysctl vm.swapusage >> "$OUT/swap.txt"
case ${1:?} in
tests)
    cargo test --release --locked --lib --test prompt --test prefix --test ngram --test expert_slots --test prompt_experts --test speculation_device --test draft_run -- --nocapture \
        2>&1 | tee "$OUT/tests.log" | grep -E '^test |^error'
    cargo build --release --locked --example plain_step ;;
cold) times cold rows-late,best,lead-3 --cold-rows --tokens 1000,4000 ;;
lead) times lead best,lead-8,lead-10 --cold-rows --tokens 4000 ;;
# The forms of QWEN4-90, the default since then, against the ones before.
experts) times experts "best,best-one_sum@pair-hold32-step32-once-bf16" --tokens "${TOKENS:-64,1000,4000}" ;;
warm) times warm rows-late,best --tokens 1000,4000 ;;
esac
sysctl vm.swapusage >> "$OUT/swap.txt"
