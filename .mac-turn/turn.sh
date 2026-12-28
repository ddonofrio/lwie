#!/bin/sh
# Issues 232, 233 and 229, one Mac turn. Run from a checkout of claude/project-thread-rz85hu, with
# WORK, BENCHPY, V4, LWIE_TEST_GGUF and LWIE_MTP_GGUF set as in issue-223/commands.md.
#   sh turn.sh OUT build    test binary and driver, no timing (about 8 min, needs no idle Mac)
#   sh turn.sh OUT check    bits, whole steps, first choices, code and prose (about 10 min)
#   sh turn.sh OUT beside   the same requests beside llama.cpp (about 18 min), only if `check` ends with CHECK_OK
set -eu
HERE=$(cd "$(dirname "$0")" && pwd); STAGE=$2; mkdir -p "$1"; OUT=$(cd "$1" && pwd); ROOT=$PWD
export OURS=$ROOT PYTHONPATH=$ROOT/benchmarks
CRATE=$ROOT/modules/apple-m5-pro/qwen3.5/compute
case $STAGE in
build)
    cd "$CRATE"; cargo test --release --lib --no-run 2>&1 | tee "$OUT/build.log"
    T=$(sed -n 's/^ *Executable .*(\(.*\)).*/\1/p' "$OUT/build.log" | tail -1)
    case $T in /*) ;; *) T=$CRATE/$T;; esac
    test -f "$T" && test -x "$T"; echo "$T" > "$OUT/test-binary"
    cd "$ROOT"; "$BENCHPY" -B "$HERE/beside.py" build "$OUT/driver";;
check)
    cd "$CRATE"; TEST=$(cat "$OUT/test-binary")
    one() { # LABEL TEST-NAME
        python3 -m tools.steady run "$OUT" "$1" -- "$TEST" --ignored --nocapture --test-threads=1 "$2" > "$OUT/$1.log" 2>&1 || true
        grep "^CONCURRENT\|^MATRIX_\|^SEQ_WIDTH\|^test result\|panicked" "$OUT/$1.log" || true
        set -- "$1" $(sed -n 's/.*MATRIX_INTERVAL \([0-9]*\) \([0-9]*\).*/\1 \2/p' "$OUT/$1.log")
        if [ $# -eq 3 ]; then python3 -m tools.steady judge "$OUT/$1.samples.jsonl" "$2" "$3" | tee "$OUT/$1.judged.json" || true; fi
        # A kernel or an order that is wrong is not worth timing.
        grep -q "test result: ok. [1-9]" "$OUT/$1.log" || { tail -30 "$OUT/$1.log"; echo "CHECK_FAILED $1"; exit 1; }; }
    one bits-concurrent a_concurrent_joint_pass_keeps_the_bits_of_a_serial_one
    one bits-rollback sequences_speculative_lanes_roll_back_each_sequence_to_its_plain_steps
    one bits-tails group_tails_of_eight_sequences_match_each_sequence_alone
    one bits-pair d02_paired_draft_tails_keep_lanes_independent_after_unequal_verdicts
    LWIE_MATRIX_HOLDS= one choices matrix_products_keep_the_first_choices_of_plain_steps
    export LWIE_MATRIX_CONTEXT=10000 LWIE_MATRIX_ROUNDS=3 LWIE_MATRIX_STEPS=8
    LWIE_MATRIX_ARMS=8x1:exact,8x1:registers,8x1:stored,8x1:joint,8x1:screened,2x1:exact,4x1:exact,2x4:joint,2x8:joint,4x4:joint,4x8:joint,8x2:joint,8x4:joint \
        one steps matrix_products_measured_in_whole_steps
    unset LWIE_MATRIX_CONTEXT LWIE_MATRIX_ROUNDS LWIE_MATRIX_STEPS
    one replies wide_passes_pay_for_two_and_four_requests_of_code_and_prose
    echo CHECK_OK;;
beside)
    cd "$ROOT"
    # REQUESTS, arms, action and folder. Each folder uses the one driver.
    for run in "4 default,llama,default16,default run-mtp four-mtp" "2 default,llama,default run-mtp two-mtp" \
               "8 default,default16 run-mtp eight-mtp" "8 default,llama,llama,default run eight-plain"; do
        set -- $run; mkdir -p "$OUT/$4"; ln -sfn "$OUT/driver/driver" "$OUT/$4/driver"
        REQUESTS=$1 ARMS=$2 "$BENCHPY" -B "$HERE/beside.py" $3 "$OUT/$4" || exit 1
    done;;
*) echo "build, check or beside" >&2; exit 2;;
esac
# Gives the fan back for the whole Mac. A build must not do that to another thread's timing.
test "$STAGE" = build || python3 -m tools.steady release || true
