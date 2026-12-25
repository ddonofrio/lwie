#!/bin/bash
# Issue 91, about 8 minutes: `router_shared` with enough visits, `rounded_blocks` at 32,000 and 99,000 tokens.
# The fidelity gate comes after it, by hand, with --arm +router_shared (its texts are too short for `rounded_blocks`).
#   NEW=TREE OUT=NEW-FOLDER TEXT=long.txt forms.sh        TREE is the head of forms.bundle.
set -euo pipefail
new=${NEW:?} out=${OUT:?} text=${TEXT:?}
model=/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
mkdir "$out"
cd "$new/modules/apple-m5-pro/qwen4/compute"
git log -1 --format='tree %H %s'
sysctl vm.swapusage
cargo build --release --locked --example plain_step
cargo test --release --locked --test choice the_matrix_units_leave
cargo test --release --locked --test prompt rows_that_choose_their
step() { cargo run --release --locked --example plain_step -- "$model" "$@"; }
step prompt "$text" --visits 12 --arms best,+router_shared --tokens 1025,4000 | tee "$out/router.tsv"
step prompt "$text" --visits 2 --arms best,+rounded_blocks --tokens 32000 | tee "$out/blocks.tsv"
step prompt "$text" --visits 1 --arms stages,stages+rounded_blocks --tokens 99000 | tee "$out/stages.tsv"
sysctl vm.swapusage
