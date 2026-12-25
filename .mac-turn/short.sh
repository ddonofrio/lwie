#!/bin/bash
# PR 202, about 6 minutes: the prompt's device tests, and the router's forms for prompts of 65 to 769 tokens.
#   NEW=TREE OUT=NEW-FOLDER TEXT=long.txt short.sh        TREE is the head of short.bundle.
set -euo pipefail
new=${NEW:?} out=${OUT:?} text=${TEXT:?}
model=/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
mkdir "$out"
cd "$new/modules/apple-m5-pro/qwen4/compute"
git log -1 --format='tree %H %s'
sysctl vm.swapusage
cargo build --release --locked --example plain_step
cargo test --release --locked --lib prompt
cargo test --release --locked --test prompt
cargo run --release --locked --example plain_step -- "$model" prompt "$text" --visits 12 \
  --arms best,best-router_shared,best-router_shared+router_staged --tokens 65,129,257,449,513,769 | tee "$out/short.tsv"
sysctl vm.swapusage
