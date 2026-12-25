#!/bin/bash
# The measurements of issue 92 on the Mac mini: run.sh PART. Run it in the crate of
# the compute engine, with nothing else on the machine.
#   MODEL  first file of the model       E       folder of issue 43's evidence
#   LONG   tokens of `code-100k`         OUT     folder for the results
#   SPLASH_BIN, SPLASH_LIB, MODEL_ROOT   what fidelity.py capture takes
#   STATE  the form of the recurrent state to compare with the default, or state_rounded
#   BASE   the arm that both have, or best
#   PYTHON a Python 3.11 or later with numpy
set -euo pipefail
: "${MODEL:?}" "${E:?}" "${LONG:?}" "${OUT:?}" "${PYTHON:?}"
STATE=${STATE:-state_rounded}
BASE=${BASE:-best}
root=$(git rev-parse --show-toplevel)
here=$root/benchmarks/results/qwen4-long-context
tool=$root/benchmarks/fidelity.py
step() { /usr/bin/time -l target/release/examples/plain_step "$MODEL" "$@"; }
note() { { echo "$1"; date -u; git rev-parse HEAD; sysctl vm.swapusage; df -h "$OUT" | tail -1; } >> "$OUT/conditions.txt"; }
capture() { # LENGTH ROWS
  "$PYTHON" "$tool" capture "$OUT/texts/$1" "$OUT/splash-$1-$2" --window-rows "$2" --binary "${SPLASH_BIN:?}" \
    --metallib "${SPLASH_LIB:?}" --model-root "${MODEL_ROOT:?}" | tee "$OUT/splash-$1-$2.jsonl"
  grep -h -i slots "$OUT/splash-$1-$2"/*/teacher-logits.log | sort | uniq -c
}
prompts() { "$PYTHON" -c 'import json,sys; print(",".join(str(t["prompt"]) for t in json.load(open(sys.argv[1]))))' "$OUT/texts/$1/texts.json"; }
lwie() { # LENGTH NAME ARM MORE...
  local length=$1 name=$2 arm=$3; shift 3
  step score "$OUT/texts/$length/sequences.txt" "$OUT/$name-$length" --prompts "$(prompts "$length")" --arm "$arm" "$@" \
    > "$OUT/$name-$length.tsv" 2> "$OUT/$name-$length.err"
  rm "$OUT/$name-$length"/block-*.f32 "$OUT/$name-$length/hidden.f32"
}
mkdir -p "$OUT"
pgrep -fl 'splash|lwied' && { echo 'Something else is running'; exit 1; }
note "start $*"
case "$1" in
  build) cargo build --release --locked --example plain_step --example long_context --example attention_time ;;
  texts) "$PYTHON" "$here/texts.py" "$E/texts-issue-49" "$LONG" "$OUT/texts" ;;
  # The fidelity after prompts of one length, 8k or 32k: Splash by two routes, then a
  # reply's route in LWIE (the prompt pass, then passes of 8 rows) with both states.
  fidelity)
    capture "$2" 1024
    capture "$2" 256
    lwie "$2" best $BASE --after-prompt --rows 8
    lwie "$2" state $BASE+$STATE --after-prompt --rows 8
    "$PYTHON" "$here/score.py" "$tool" "$OUT/splash-$2-1024" "$OUT/splash-$2-256" "$OUT/fidelity-$2.json" \
      best="$OUT/best-$2" "$STATE=$OUT/state-$2" | tee "$OUT/fidelity-$2.tsv"
    rm "$OUT/splash-$2-256"/*/logits.f32 "$OUT/best-$2/logits.f32" "$OUT/state-$2/logits.f32" ;;
  # The rows of the prompt pass itself, which then also reads the scored part.
  chunks)
    lwie "$2" chunks $BASE --chunks
    lwie "$2" chunks-state $BASE+$STATE --chunks
    "$PYTHON" "$here/score.py" "$tool" "$OUT/splash-$2-1024" - "$OUT/chunks-$2.json" \
      chunks="$OUT/chunks-$2" "chunks-$STATE=$OUT/chunks-state-$2" | tee "$OUT/chunks-$2.tsv"
    rm "$OUT/chunks-$2/logits.f32" "$OUT/chunks-state-$2/logits.f32" ;;
  # Times of whole passes, the memory, and what a change of the store costs.
  passes) /usr/bin/time -l target/release/examples/long_context "$MODEL" "$LONG" --at 1000,8000,32000,97000 \
      > "$OUT/passes.tsv" 2> "$OUT/passes.err" ;;
  *) echo "Unknown part $1"; exit 1 ;;
esac
note "end $*"
