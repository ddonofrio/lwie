#!/bin/bash
# The Mac runs that compare expert stores of other sizes (issue #190).
#   turn.sh count       missing experts over recorded routes, processor only, beside no timed run
#   turn.sh build       before the turn, when nobody measures
#   turn.sh peak        the peak at the end of a prompt of 100,000 tokens, with and without Options::grow_under
#   turn.sh compare     whole prompts and replies in the arms of steady_turns.py, one process for each visit
# It never deletes anything. WORK is a checkout of the commit under test, OUT takes the results.
set -euo pipefail
repo=${REPO:-$HOME/code/lwie}
work=${WORK:?a checkout of the branch}
out=${OUT:-$HOME/lwie-store-results}
model=${MODEL:-${SPLASH:-$HOME/code/splash}/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
routes=${ROUTES:-$HOME/lwie-expert-store-results/issue-190}
long=${LONG:-$HOME/lwie-prompt-results/turn-1/long.txt}
here=$work/benchmarks/results
engine=$work/modules/apple-m5-pro/qwen4/compute
mkdir -p "$out"
export OUT=$out WORK=$work MODEL=$model
case "${1:?see the top of this file}" in
count)
    cd "$engine"
    nice cargo build --release --locked --example store_sizes
    nice "$engine/target/release/examples/store_sizes" "$routes/code100k" "$routes/32k" > "$out/sizes.tsv"
    wc -l "$out/sizes.tsv" ;;
build)
    "$here/qwen4-prefix-reuse/turn.sh" build
    (cd "$engine" && cargo build --release --locked --example plain_step)
    python3 "$here/qwen4-memory/prose.py" "$repo/.build/qwen4-baseline-evidence/prompts.json" "$out/prompts.json" ;;
peak)
    cd "$work/benchmarks"
    python3 -m tools.steady run "$out/peak-$(date +%H%M)" peak -- "$engine/target/release/examples/plain_step" "$model" peak "$long" --tokens "${TOKENS:-100000}" ;;
compare)
    PROMPTS=$out/prompts.json CELLS=${CELLS:-code-32k:16000,code-32k,prose-32k,code-100k,prose-100k} \
        ROUNDS=${ROUNDS:-1} ARMS=${ARMS:-abiiba} "$here/qwen4-prefix-reuse/turn.sh" generate ;;
*) echo "unknown part $1"; exit 1 ;;
esac
