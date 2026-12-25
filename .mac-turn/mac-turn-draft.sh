#!/bin/bash
# The second turn of issue 123 on the Mac mini, about 10 minutes. Run in modules/apple-m5-pro/qwen4/compute.
# Usage: OUT=folder mac-turn-draft.sh MODEL DRAFT SEQUENCES
set -uo pipefail
model=$1 draft=$2 texts=$3; : "${OUT:?}"; mkdir -p "$OUT"
began=$(date +%s)
note() { echo "$(( $(date +%s) - began )) s: $*" | tee -a "$OUT/turn.log"; sysctl -n vm.swapusage >> "$OUT/turn.log"; pmset -g therm >> "$OUT/turn.log" 2>&1; }
git log -1 --format=%H > "$OUT/commit"; note start
cargo build --release --locked --quiet --example speculate || exit 1; note built
# A failure ends the turn: no time counts before these pass.
for test in speculation_device verify; do
    cargo test --release --locked --quiet --test $test -- --nocapture --test-threads=1 > "$OUT/$test.log" 2>&1 || { note "$test FAILED"; tail -30 "$OUT/$test.log"; exit 1; }
done
note tested
ran() {
    local name=$1; shift
    cargo run --release --locked --quiet --example speculate -- "$model" "$draft" "$texts" 512 --prompts 49,38,42,43 "$@" > "$OUT/$name.jsonl" 2> "$OUT/$name.err"
    note "$name: exit $?"
}
# The same rows and the same bits, so each pair is the same work.
ran same --arms 1x4r,1x4dr --visits 7
ran own --arms 1x4,1x4d --visits 6
