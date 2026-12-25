#!/bin/bash
# Issue 144: scores the forms that run.sh made. Usage: score.sh, with summary.py and costs.json beside it. About a minute of the CPU.
# RECORDS holds TEXTS_L, texts, target-l, block-l, block-g and the lattices. REPLAY is a build of the replay that knows "rows": "learned".
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
base=/Users/diego/code/lwie/.build/issue-121
records=${RECORDS:-$base}; out=${OUT:-$records/forms}
replay=${REPLAY:-$base/replay/modules/apple-m5-pro/qwen4/compute/target/release/examples/replay}
py=${PY:-/Users/diego/code/lwie/.build/qwen4-drafts-evidence/venv/bin/python}
bench=${BENCH:-$out/source/benchmarks}; forms=${FORMS:-$bench/replay/forms-block.json}
export PYTHONDONTWRITEBYTECODE=1
scored=$out/scored; rm -rf "${scored:?}"; mkdir -p "$scored"
if [ -z "${RECORD_L:-}" ]; then
  RECORD_L=$scored/record-l; RECORD_G=$scored/record-g
  "$py" "$bench/replay_record.py" "$records/TEXTS_L" "$RECORD_L" --target "${TARGET_L:-$records/target-l}" --draft incoai="$records/lattice-incoai-l" --block "${BLOCK_L:-$records/block-l}"
  "$py" "$bench/replay_record.py" "$records/texts" "$RECORD_G" --draft incoai="$records/lattice-incoai-g" --block "${BLOCK_G:-$records/block-g}"
fi
for k in l g; do
  record=$RECORD_L; arm='{"draft": "incoai", "rows": "learned", "flat": 0.75}'
  [ $k = g ] && { record=$RECORD_G; arm='{"draft": "incoai", "rows": "learned"}'; }
  "$py" "$bench/second_opinion.py" "$record" "$out/$k" --write "$scored/$k" --arm "$arm" > "$scored/$k.txt"
  # At temperature 0 the weights of the sampled texts serve: those fitted there suit one guess and spoil the choice of rows.
  for form in "$scored/$k"/*/; do cp "$scored/l/$(basename "$form")/arms.json" "$form/arms-l.json"; "$replay" "$form" "$here/costs.json" "$form/arms-l.json" "${COUNT:-128}" > "$form/replay.jsonl"; done
  cat "$scored/$k.txt"
done
"$py" "$here/summary.py" "$scored" "$forms" | tee "$scored/summary.md"
