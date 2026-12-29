#!/bin/bash
# One stage at a time in registers, in passes of 1 and of 8 rows (issue 88). Run it in the
# crate of the compute engine after `cargo build --release --locked --example plain_step`,
# with nothing else on the machine and 5 GB of disk free. The same command goes on after a stop.
#   MODEL   first file of the model
#   OUT     folder for the results
#   PYTHON  a Python 3.11 or later with numpy
#   ARMS    the stages, `none` for the engine as it is and `all` for every one
set -euo pipefail
: "${MODEL:?}" "${OUT:?}" "${PYTHON:?}"
root=$(git rev-parse --show-toplevel)
here=$root/benchmarks/results/qwen4-verify-pass
texts=$root/benchmarks/results/qwen4-splash-baseline/reference/sequences.txt
mkdir -p "$OUT"
pgrep -xl 'splash|lwied|teacher-logits' && { echo 'Something else is running'; exit 1; }
{ date -u; git rev-parse HEAD; sysctl vm.swapusage; } >> "$OUT/conditions.txt"
for arm in ${ARMS:-none all experts products mixes attention ngram head}; do
  for rows in 1 8; do
    name=$arm-$rows
    [ ! -e "$OUT/$name.npz" ] || continue
    registers=(--registers "$arm")
    [ "$arm" != none ] || registers=()
    rm -rf "${OUT:?}/$name"  # Of a run that stopped
    target/release/examples/plain_step "$MODEL" score "$texts" "$OUT/$name" --prompts 49,38,42,43 --rows "$rows" \
      ${registers[@]+"${registers[@]}"} > "$OUT/$name.tsv" 2> "$OUT/$name.err"
    "$PYTHON" "$here/stages.py" reduce "$root/benchmarks/fidelity.py" "$OUT/$name" "$OUT/$name.part.npz"
    mv "$OUT/$name.part.npz" "$OUT/$name.npz"
    rm -r "${OUT:?}/$name"
  done
done
"$PYTHON" "$here/stages.py" report "$OUT" | tee "$OUT/stages.tsv"
