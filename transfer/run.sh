#!/bin/bash
# Issue 144, step 1. Usage: bash run.sh, with source.tgz beside it. Nothing else may run on the Mac.
# A second call goes on where the first one stopped, with the trunk's streams it kept.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
records=${RECORDS:-/Users/diego/code/lwie/.build/issue-121}
model=${MODEL:-"/Users/diego/code/splash/home/Library/Application Support/Splash/models/.resolved/2f199c0c85f48bcd8c0654d2682fa4a14c53c92b90126d301818b5f7d7678a39/target/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"}
out=${OUT:-$records/forms}
for need in "$model" "$here/source.tgz" "$records"/{TEXTS_L,texts}/texts.json "$records"/lattice-incoai-{l,g}/lattices.json; do
  [ -e "$need" ] || { echo "Missing: $need" >&2; exit 1; }
done
mkdir -p "$out/source"
tar xzf "$here/source.tgz" -C "$out/source"
compute=$out/source/modules/apple-m5-pro/qwen4/compute
grep -q "^\[workspace\]" "$compute/Cargo.toml" || printf "\n[workspace]\n" >> "$compute/Cargo.toml"  # not a part of the checkout around it
(cd "$compute" && cargo build --release --locked --example second_opinion)
for pair in l:TEXTS_L g:texts; do
  kind=${pair%%:*}
  mkdir -p "$out/$kind"
  # The program refuses a form's folder that exists, so one cut short is not taken for whole.
  find "$out/$kind" -mindepth 1 -maxdepth 1 -type d -exec rm -r {} +
  "$compute/target/release/examples/second_opinion" "$model" "$records/${pair#*:}" "$records/lattice-incoai-$kind" \
    "$out/source/benchmarks/replay/forms-block.json" "$out/$kind" 2>&1 | tee "$out/$kind.log"
done
COPYFILE_DISABLE=1 tar czf "$out/forms.tgz" -C "$out" --exclude '*.streams.f32' l g l.log g.log
ls -l "$out/forms.tgz"
shasum -a 256 "$out/forms.tgz"
