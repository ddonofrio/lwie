#!/bin/bash
# PR 202 and issue 211 under the rule of benchmarks/steady.md (PR 212), about 12 minutes.
#   NEW=TREE STEADY=TREE-WITH-PR-212 OUT=NEW-FOLDER TEXT=long.txt router.sh     NEW is the head of rate.bundle.
# A step that steady.py refuses is run once more by hand, under another label. Its times do not count.
set -uo pipefail
new=${NEW:?} steady=${STEADY:?} out=${OUT:?} text=${TEXT:?}
model=/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
mkdir "$out" || exit 1
cd "$new/modules/apple-m5-pro/qwen4/compute" || exit 1
git log -1 --format='tree %H %s'
sysctl vm.swapusage
cargo build --release --locked --example plain_step || exit 1
cargo test --release --locked --lib prompt -- --nocapture || exit 1
cargo test --release --locked --test prompt || exit 1
program=$(cargo metadata --format-version 1 --no-deps --offline | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')/release/examples/plain_step
step() {
  label=$1; shift
  (cd "$steady" && PYTHONPATH=benchmarks python3 -m tools.steady run "$out" "$label" -- "$program" "$model" "$@") | tee "$out/$label.tsv"
  echo "$label: exit ${PIPESTATUS[0]}"
}
near=+router_near+router_direct
# Issue 211: the stage of each form.
step stages prompt "$text" --visits 2 --tokens 32000 \
  --arms stages,stages+router_near,stages+router_direct,stages$near,stages$near+router_joined,stages$near+router_rounded
# PR 202: whole prompts against the forms before.
step short prompt "$text" --visits 12 --arms best,best-router_shared,best-router_shared+router_staged --tokens 65,129,257,449,513,769
step whole prompt "$text" --visits 8 --arms best,best-router_shared,$near --tokens 1025,4000
# Rows whose experts differ from sums in f64.
step checks prompt "$text" --visits 1 --arms checks,checks$near+router_joined,checks+router_rounded --tokens 4000
sysctl vm.swapusage
