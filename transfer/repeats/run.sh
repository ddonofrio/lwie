#!/bin/bash
# Issue 121, repeating replies, after `repeats.py generate requests.json $R` and with the server stopped.
# Usage: run.sh STEP, with STEP texts | capture | drafts | replay | pack, in this order. TREE is the checkout of branch replay.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=/Users/diego/code/lwie/.build
R=${R:-$base/issue-121/repeats}
TREE=${TREE:-$base/issue-121/replay}
PY=${PY:-$base/qwen4-drafts-evidence/venv/bin/python}   # has NumPy and gguf
SPLASH_PY=${SPLASH_PY:-$PY}                              # has Splash's tokenizer library
SPLASH=${SPLASH:-/Users/diego/code/splash/src}           # only read: its built teacher-logits
SOURCE=${SOURCE:-$HOME/lwie-splash-profile/src}
MODEL_ROOT=${MODEL_ROOT:-"/Users/diego/code/splash/home/Library/Application Support/Splash/models/.resolved/2f199c0c85f48bcd8c0654d2682fa4a14c53c92b90126d301818b5f7d7678a39"}
MODEL=${MODEL:-$MODEL_ROOT/target/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
INCOAI=${INCOAI:-$base/qwen4-drafts-evidence/incoai}
export PYTHONPATH=$TREE/benchmarks PYTHONDONTWRITEBYTECODE=1
b=$TREE/benchmarks
case "$1" in
texts)
  "$SPLASH_PY" "$here/repeats.py" texts "$R" --splash-source "$SOURCE" --model-root "$MODEL_ROOT" ;;
capture)
  for K in sampled greedy; do
    "$SPLASH_PY" "$b/fidelity.py" capture "$R/$K/texts" "$R/$K/captures" --captures \
      --binary "$SPLASH/build/engine-tests/teacher-logits" --metallib "$SPLASH/build/splash.metallib" --model-root "$MODEL_ROOT"
    "$PY" "$b/drafts.py" best "$R/$K/captures"
    find "$R/$K/captures" -name logits.f32 -delete
  done ;;
drafts)
  for K in sampled greedy; do
    "$PY" "$b/dflash.py" "$MODEL" "$INCOAI" "$R/$K/texts" "$R/$K/captures" "$R/$K/incoai"
    "$PY" "$b/draft_lattices.py" "$MODEL" "$INCOAI" "$R/$K/texts" "$R/$K/captures" "$R/$K/incoai" "$R/$K/lattice"
  done ;;
replay)
  "$PY" "$b/replay_record.py" "$R/sampled/texts" "$R/record-sampled" --target "$R/sampled/captures" --draft incoai="$R/sampled/lattice"
  "$PY" "$b/replay_record.py" "$R/greedy/texts" "$R/record-greedy" --draft incoai="$R/greedy/lattice"
  compute=$TREE/modules/apple-m5-pro/qwen4/compute
  (cd "$compute" && cargo build --release --locked --example replay)
  for K in sampled greedy; do
    "$compute/target/release/examples/replay" "$R/record-$K" "$here/costs-cycle.json" "$here/arms-$K.json" "${COUNT:-128}" > "$R/replay-$K.jsonl"
    echo "== $K"; "$PY" "$b/replay_report.py" "$R/replay-$K.jsonl"; "$PY" "$here/per.py" "$R/replay-$K.jsonl"
  done ;;
pack)
  find "$R/sampled/captures" "$R/greedy/captures" -name captures.f32 -delete
  COPYFILE_DISABLE=1 tar czf "$R/repeats.tgz" -C "$R" sampled/visits.json greedy/visits.json record-sampled record-greedy
  ls -l "$R/repeats.tgz"; shasum -a 256 "$R/repeats.tgz" ;;
*) echo "texts | capture | drafts | replay | pack" >&2; exit 1 ;;
esac
