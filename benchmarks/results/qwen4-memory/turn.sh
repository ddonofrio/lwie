#!/bin/bash
# The Mac runs that compare expert stores of other sizes (issue #190).
#   turn.sh count       missing experts over recorded routes, processor only, beside no timed run
#   turn.sh build       before the turn, when nobody measures
#   turn.sh compare     whole prompts and replies in the arms of steady_turns.py, one process for each visit
#   turn.sh ends        short prompts and 129,000 tokens, in the store before 0.58.20-alpha and the one below Splash's
# It never deletes anything. WORK is a checkout of the commit under test, OUT takes the results.
set -euo pipefail
repo=${REPO:-$HOME/code/lwie}
work=${WORK:?a checkout of the branch}
out=${OUT:-$HOME/lwie-store-results}
model=${MODEL:-${SPLASH:-$HOME/code/splash}/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
routes=${ROUTES:-$HOME/lwie-expert-store-results/issue-190}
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
    PYTHONPATH=$work/benchmarks python3 "$here/qwen4-memory/prose.py" "$repo/.build/qwen4-baseline-evidence/prompts.json" "$out/prompts.json" ;;
compare)
    PROMPTS=$out/prompts.json CELLS=${CELLS:-code-32k:16000,code-32k,prose-32k,code-100k,prose-100k} \
        ROUNDS=${ROUNDS:-1} ARMS=${ARMS:-abiiba} "$here/qwen4-prefix-reuse/turn.sh" generate ;;
ends)
    # Its own file of texts, so that those of `compare` stay as they were.
    PYTHONPATH=$work/benchmarks python3 "$here/qwen4-memory/prose.py" "$repo/.build/qwen4-baseline-evidence/prompts.json" "$out/prompts-ends.json"
    PROMPTS=$out/prompts-ends.json CELLS=${CELLS:-code,prose,prose-129k} \
        ROUNDS=${ROUNDS:-1} ARMS=${ARMS:-abba} "$here/qwen4-prefix-reuse/turn.sh" generate ;;
*) echo "unknown part $1"; exit 1 ;;
esac
