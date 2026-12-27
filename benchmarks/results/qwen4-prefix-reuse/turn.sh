#!/bin/bash
# The Mac runs of QWEN4-46: what reusing the start of a prompt saves, and what the copies cost.
#   turn.sh build       before the turn, when nobody measures
#   turn.sh tests       bits of resumed prompts on the GPU, and the draft that goes back
#   turn.sh bits        the real model: prompts of 9,000 and 32,000 tokens resumed at copies inside, against whole ones, bit for bit
#   turn.sh repeat      a seed repeats its reply, also from a copy
#   turn.sh turn        the first token of a second turn: goes on, edited, read whole. Four processes
#   turn.sh prepare     the time to render and tokenize a prompt of 100,000 tokens (QWEN4-45), read twice
#   turn.sh generate    whole prompts and the rate of their replies with 3 copies and with 0. Eight processes, ABBA BAAB
#                       ARMS="2112 1221" compares other numbers, only if 3 copies cost something
# `turn` and `generate` follow benchmarks/steady.md. STEADY is a checkout with PR 212 or later.
# WORK is a checkout of the commit under test. OUT takes the results. It never deletes anything.
set -euo pipefail
repo=${REPO:-$HOME/code/lwie}
work=${WORK:?a checkout of the branch}
out=${OUT:-$HOME/lwie-prefix-results}
model=${MODEL:-${SPLASH:-$HOME/code/splash}/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
draft=${DRAFT:-$repo/.build/qwen4-drafts-evidence/incoai}
prompts=${PROMPTS:-$repo/.build/qwen4-baseline-evidence/prompts.json}
bin=$work/target/release
engine=$work/modules/apple-m5-pro/qwen4/compute
mkdir -p "$out"
# The SDK includes the profile. A second copy in a folder would be refused.
unset LWIE_PROFILE_DIR
export LWIE_MODULE_PATH=$bin/liblwie_module_qwen4.dylib LWIE_HOME=$out/home
install -d -m 700 "$LWIE_HOME"
note() { { date -u; sysctl vm.swapusage; memory_pressure -Q | tail -1; } | tee -a "$out/conditions.txt"; }
idle() { if pgrep -xl 'splash|lwied|speculate|ids|repeat|turns|plain_step'; then echo 'Another engine runs'; exit 1; fi; }
timed() { /usr/bin/time -l "$@"; }

if [ "${1:?see the top of this file}" != build ]; then idle; note; fi
case "$1" in
build)
    cd "$work"
    cargo build --release --locked -p lwie-module-qwen4
    cargo build --release --locked -p lwie --example repeat --example turns
    (cd "$engine" && cargo test --release --locked --no-run --test prefix --test draft_run --test prompt --test speculation_device --test room && cargo build --release --locked --example plain_step)
    python3 -c 'import json,sys; json.dump({"draft":sys.argv[1],"prefix_snapshots":3}, open(sys.argv[2],"w"))' "$draft" "$out/settings.json"
    git rev-parse HEAD | tee "$out/commit.txt" ;;
tests)
    cd "$engine"
    cargo test --release --locked --test prefix --test draft_run --test prompt --test speculation_device -- --test-threads=1 2>&1 | tee "$out/tests.log" | grep -E '^test |panicked|error' ;;
bits)
    long=${LONG:-$HOME/lwie-prompt-results/turn-1/long.txt}
    step=$engine/target/release/examples/plain_step
    timed "$step" "$model" resume "$long" --tokens 9000 --context 10000 2> "$out/bits-9k.err" | tee "$out/bits-9k.tsv"
    timed "$step" "$model" resume "$long" --tokens 32000 --context 33000 --cuts 2112,16384,30976,31744,31936 2> "$out/bits-32k.err" | tee "$out/bits-32k.tsv" ;;
repeat)
    timed "$bin/examples/repeat" "$model" 256 "$out/settings.json" > "$out/repeat.jsonl" 2> "$out/repeat.err" || { tail -5 "$out/repeat.err"; exit 1; } ;;
prepare)
    export PYTHONPATH=${STEADY:-$work}/benchmarks
    found=$out/prepare-$(date +%H%M)
    python3 "$(dirname "$0")/steady_turns.py" "$found" generate "$bin/examples/turns" "$model" "$prompts" "$out/settings.json" code-100k 1 3
    python3 -c 'import json,sys
for line in map(json.loads, open(sys.argv[1])): print({name: line[name] for name in ("arm", "prompt_tokens", "prepare_ms", "session_ms", "prompt_ms", "first_seconds", "accepted")})' "$found/results.jsonl" ;;
turn|generate)
    export PYTHONPATH=${STEADY:-$work}/benchmarks
    if [ "$1" = turn ]; then arms=${ARMS:-3333}; rounds=${ROUNDS:-2}; else arms=${ARMS:-3003 0330}; rounds=${ROUNDS:-4}; fi
    python3 "$(dirname "$0")/steady_turns.py" "$out/$1-$(date +%H%M)" "$1" "$bin/examples/turns" "$model" "$prompts" "$out/settings.json" \
        "${CELLS:-code-32k:16000,code-32k}" "$rounds" "$arms" ;;
*) echo "unknown part $1"; exit 1 ;;
esac
[ "$1" = build ] || note
