#!/bin/sh
# Issue 223, first turn, about 25 minutes in two stages. Run from a checkout of claude/project-thread-rz85hu:
#   LWIE_TEST_GGUF=... sh turn.sh OUT shapes    distance and times of each shape (about 7 min)
# Put the fastest shape of each layout in EIGHT (src/spec_matrix.rs). Then:
#   LWIE_TEST_GGUF=... sh turn.sh OUT steps     whole steps, first choices of every form (about 15 min)
# Then `beside.py answers` (2 min) compares the answers with the reference. Build its driver before the turn.
set -eu
OUT=$1; STAGE=$2; mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
export PYTHONPATH="$PWD/benchmarks"
cd modules/apple-m5-pro/qwen3.5/compute
cargo test --release --lib --no-run 2>&1 | tee "$OUT/build-$STAGE.log"
TEST=$(sed -n 's/.*(\(target[^)]*\)).*/\1/p' "$OUT/build-$STAGE.log" | tail -1); TEST="$PWD/$TEST"
test -x "$TEST"
timed() { # LABEL TEST: judge only the interval that the test prints. The choices have none
    label=$1; python3 -m tools.steady run "$OUT" "$label" -- "$TEST" --ignored --nocapture --exact "native_model::spec_matrix_check::$2" > "$OUT/$label.log" 2>&1 || true
    set -- $(sed -n 's/.*MATRIX_INTERVAL \([0-9]*\) \([0-9]*\).*/\1 \2/p' "$OUT/$label.log")
    test $# -eq 0 || python3 -m tools.steady judge "$OUT/$label.samples.jsonl" "$@" | tee "$OUT/$label.judged.json" || true; }
case $STAGE in
shapes)
    # A kernel that is wrong is not worth timing: stop here if this fails.
    timed near matrix_products_stay_near_the_single_position_kernel
    grep -q "test result: ok. 1 passed" "$OUT/near.log" || { tail -30 "$OUT/near.log"; exit 1; }
    # Short runs: products alone reach 101 C in about 19 s.
    export LWIE_MATRIX_ROUNDS=4
    for i in 1 2 3 4; do
        LWIE_MATRIX_SWEEP=8:bf16:4:1,8:bf16:8:1,8:bf16:16:1,8:fp16:8:1,8:stored:8:1,8:stored:16:1,8:fp32:8:1,8:simd:4:1,8:simd:8:1 \
            timed "place-$i" matrix_products_measured_in_place; done
    for i in 1 2; do
        LWIE_MATRIX_SWEEP=16:bf16:4:1,16:bf16:8:1,16:fp16:8:1,16:fp32:8:1,16:stored:8:1,16:simd:4:1,16:stored:4:3 \
            timed "wide-$i" matrix_products_measured_in_place; done;;
steps)
    export LWIE_MATRIX_CONTEXT=10000
    for i in ${RUNS:-1 2 3 4}; do timed "steps-$i" matrix_products_measured_in_whole_steps; done
    for context in ${CONTEXTS:-512 2000}; do LWIE_MATRIX_CONTEXT=$context timed "choices-$context" matrix_products_keep_the_first_choices_of_plain_steps; done;;
*) echo "shapes or steps" >&2; exit 2;;
esac
python3 -m tools.steady release
grep -h "MATRIX_\|test result" "$OUT"/*.log > "$OUT/summary.txt"; cat "$OUT/summary.txt"
