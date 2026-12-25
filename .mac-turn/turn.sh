#!/bin/bash
# Issue 91, about 10 minutes: the router whose weights four SIMD groups share, and every stage at 99,000 tokens.
#   NEW=TREE OUT=NEW-FOLDER TEXT=long.txt turn.sh        TREE is the head of router.bundle.
set -euo pipefail
new=${NEW:?} out=${OUT:?} text=${TEXT:?}
model=/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
mkdir "$out"
cd "$new/modules/apple-m5-pro/qwen4/compute"
git log -1 --format='tree %H %s'
sysctl vm.swapusage
cargo build --release --locked --example plain_step
cargo test --release --locked --lib router -- --nocapture
cargo test --release --locked --test prompt every_form
step() { cargo run --release --locked --example plain_step -- "$model" "$@"; }
step prompt "$text" --visits 4 --arms best,+router_shared --tokens 1025,4000 | tee "$out/short.tsv"
step prompt "$text" --visits 2 --arms best,+router_shared --tokens 32000 | tee "$out/32k.tsv"
sysctl vm.swapusage
step prompt "$text" --visits 1 --arms stages,stages+router_shared+state_rounded --tokens 99000 | tee "$out/stages.tsv"
step routes "$text" "$out/routes" --most 99000 2>&1 | tee "$out/rooms.txt"
rm "$out/routes/experts.u16"
sysctl vm.swapusage
