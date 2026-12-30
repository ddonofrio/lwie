#!/bin/bash
# The measurements of issue 92 on the Mac mini: run.sh PART. Run it in the crate of
# the compute engine, with nothing else on the machine.
#   MODEL  first file of the model       E       folder of issue 43's evidence
#   LONG   tokens of `code-100k`         OUT     folder for the results
#   SPLASH_BIN, SPLASH_LIB, MODEL_ROOT   what fidelity.py capture takes
#   BASE   the arm that the others change, or best
#   FIRST  for `forms`, the results of the runs before; OUT is another folder then
#   FORMS  for `forms`, its arms, by the names in `changes`
#   PYTHON a Python 3.11 or later with numpy
set -euo pipefail
: "${MODEL:?}" "${E:?}" "${LONG:?}" "${OUT:?}" "${PYTHON:?}"
BASE=${BASE:-best}
root=$(git rev-parse --show-toplevel)
here=$root/benchmarks/results/qwen4-long-context
tool=$root/benchmarks/fidelity.py
own=$root/benchmarks/results/qwen4-splash-baseline/reference
step() { /usr/bin/time -l target/release/examples/plain_step "$MODEL" "$@"; }
note() { { echo "$1"; date -u; git rev-parse HEAD; sysctl vm.swapusage; df -h "$OUT" | tail -1; } >> "$OUT/conditions.txt"; }
capture() { # LENGTH ROWS  A capture that finished is kept
  [ ! -e "$OUT/splash-$1-$2.done" ] || return 0
  "$PYTHON" "$tool" capture "$OUT/texts/$1" "$OUT/splash-$1-$2" --window-rows "$2" --binary "${SPLASH_BIN:?}" \
    --metallib "${SPLASH_LIB:?}" --model-root "${MODEL_ROOT:?}" | tee "$OUT/splash-$1-$2.jsonl"
  touch "$OUT/splash-$1-$2.done"
}
prompts() { "$PYTHON" -c 'import json,sys; print(",".join(str(t["prompt"]) for t in json.load(open(sys.argv[1]))))' "$OUT/texts/$1/texts.json"; }
score() { # LENGTH NAME
  "$PYTHON" "$here/score.py" score "$tool" "$OUT/splash-$1-1024" "$OUT/$2" "$OUT/scores-$1/${2%-$1}.json"
}
lwie() { # LENGTH NAME ROUTE CHANGES...  A reply after a prompt, or the prompt pass alone
  local length=$1 name=$2 route=$3 changes=${4:-}
  rm -rf "${OUT:?}/$name-$length"  # Of a run that stopped
  # shellcheck disable=SC2086
  step score "$OUT/texts/$length/sequences.txt" "$OUT/$name-$length" --prompts "$(prompts "$length")" --arm "$BASE$changes" $route \
    > "$OUT/$name-$length.tsv" 2> "$OUT/$name-$length.err"
  score "$length" "$name-$length"
  rm -r "$OUT/$name-$length"
}
REPLY='--after-prompt --rows 8'
changes() { # ARM  What an arm of `forms` changes
  case $1 in
    neither) ;;
    joined) echo +state_joined ;;
    unjoined) echo -state_joined ;;
    router) echo +router_rounded ;;
    four) echo +four_lists ;;
    state) echo +state_rounded ;;
    state_four) echo +state_rounded+four_lists ;;
    three) echo +state_rounded+four_lists+router_rounded ;;
    rounded) echo +rounded_blocks ;;
    both) echo +state_joined+rounded_blocks ;;
    *) echo "Unknown arm $1" >&2; return 1 ;;
  esac
}
mkdir -p "$OUT"
# The path of the results or of Splash's folder may be in another command's line.
pgrep -xl 'splash|lwied|teacher-logits' && { echo 'Something else is running'; exit 1; }
note "start $*"
case "$1" in
  build) cargo build --release --locked --example plain_step --example long_context --example attention_time ;;
  texts) "$PYTHON" "$here/texts.py" "$E/texts-issue-49" "$LONG" "$OUT/texts" ;;
  # Twelve further texts after 32,000 tokens, in batches more-1 to more-3.
  more-texts) "$PYTHON" "$here/more.py" texts "$E" "$LONG" "$OUT/texts" ;;
  # The same twelve after 8,000 tokens, in batches mid-1 to mid-3.
  mid-texts) "$PYTHON" "$here/more.py" texts "$E" "$LONG" "$OUT/texts" 8000 mid ;;
  # The same twelve after 4,000 tokens, in batches near-1 to near-3.
  near-texts) "$PYTHON" "$here/more.py" texts "$E" "$LONG" "$OUT/texts" 4000 near ;;
  # One batch by both routes, in three forms. Its dumps go at the end, so that the
  # disk holds one batch at a time.
  more)
    "$0" splash "$2"
    lwie "$2" base "$REPLY"
    lwie "$2" old_attention "$REPLY" -attention_tiles-pair_lists
    lwie "$2" state_rounded "$REPLY" +state_rounded
    lwie "$2" chunks --chunks
    lwie "$2" chunks_old --chunks -attention_tiles-pair_lists
    lwie "$2" chunks_rounded --chunks +state_rounded
    rm "$OUT/splash-$2-1024"/*/logits.f32
    touch "$OUT/scores-$2/whole" ;;
  more-report) "$PYTHON" "$here/more.py" report "$OUT" | tee "$OUT/more.tsv" ;;
  # Texts of an earlier run or of `mid-texts`, for further forms. Splash's
  # agreement with itself is that run's, if Splash gives the same dump again.
  forms)
    if [ ! -e "$OUT/scores-$2/splash.json" ]; then
      mkdir -p "$OUT/texts" "$OUT/scores-$2"
      [ -e "$OUT/texts/$2" ] || cp -R "${FIRST:?}/texts/$2" "$OUT/texts/"
      capture "$2" 1024
      if [ -n "${FIRST:-}" ] && "$PYTHON" "$here/forms.py" same "$FIRST/splash-$2-1024.jsonl" "$OUT/splash-$2-1024.jsonl"; then
        cp "$FIRST/scores-$2/splash.json" "$OUT/scores-$2/"
      else
        "$0" splash "$2"
      fi
    fi
    for name in ${FORMS:-neither joined rounded both}; do
      changed=$(changes "$name")
      lwie "$2" "$name" "$REPLY" "$changed"
      lwie "$2" "chunks_$name" --chunks "$changed"
    done
    rm "$OUT/splash-$2-1024"/*/logits.f32
    touch "$OUT/scores-$2/whole" ;;
  # The usual texts of issue 43 after their own prompts of 38 to 49 tokens, which the
  # pass for short prompts reads. A miss of the mark is a result and does not stop the run.
  forms-usual)
    for name in ${FORMS:-neither joined rounded both}; do
      changed=$(changes "$name")
      # shellcheck disable=SC2086
      step score "$own/sequences.txt" "$OUT/usual-$name" --prompts 49,38,42,43 --arm "$BASE$changed" $REPLY \
        > "$OUT/usual-$name.tsv" 2> "$OUT/usual-$name.err"
      "$PYTHON" "$tool" compare "$E/run-4" "$OUT/usual-$name" \
        --own "$own/own.json" > "$OUT/usual-$name.json" ||
        echo "$name: the comparison ended with $?"
      rm -r "$OUT/usual-$name"
    done ;;
  # The verdict on one form over all the batches named: FORM WITHOUT WITH BATCH...
  pair) "$PYTHON" "$here/forms.py" pair "$OUT" "${@:2}" | tee "$OUT/pair-$2-$5.tsv" ;;
  forms-report) "$PYTHON" "$here/forms.py" report "$OUT" | tee "$OUT/forms.tsv" ;;
  # The fidelity after prompts of one length, 8k or 32k: Splash by two routes, then a
  # reply's route in LWIE, the prompt pass and then passes of 8 rows, in four forms.
  splash)
    mkdir -p "$OUT/scores-$2"
    capture "$2" 1024
    capture "$2" 256
    "$PYTHON" "$here/score.py" score "$tool" "$OUT/splash-$2-1024" "$OUT/splash-$2-256" "$OUT/scores-$2/splash.json"
    rm "$OUT/splash-$2-256"/*/logits.f32 ;;
  fidelity)
    lwie "$2" base "$REPLY"
    lwie "$2" state_rounded "$REPLY" +state_rounded
    lwie "$2" old_attention "$REPLY" -attention_tiles-pair_lists
    lwie "$2" split_lists "$REPLY" +split_lists
    "$0" report "$2" ;;
  # The same with the first kernels, to tell what the faster ones cost together.
  first)
    BASE=first lwie "$2" first "$REPLY"
    "$0" report "$2" ;;
  # The rows of the prompt pass itself, which then also reads the scored part.
  chunks)
    lwie "$2" chunks --chunks
    lwie "$2" chunks_rounded --chunks +state_rounded
    lwie "$2" chunks_old --chunks -attention_tiles-pair_lists
    "$0" report "$2" ;;
  report)
    (cd "$OUT/scores-$2"
     "$PYTHON" "$here/score.py" report splash.json base.json $(ls ./*.json | grep -v -e /splash.json -e /base.json)) | tee "$OUT/fidelity-$2.tsv" ;;
  # Times of whole passes, the memory, and what a change of the store costs.
  passes) /usr/bin/time -l target/release/examples/long_context "$MODEL" "$LONG" --at 1000,8000,32000,97000 \
      > "$OUT/passes.tsv" 2> "$OUT/passes.err" ;;
  *) echo "Unknown part $1"; exit 1 ;;
esac
note "end $*"
