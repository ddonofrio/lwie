#!/bin/bash
# The sifted choice of blocks (issue 91), about 8 minutes.
#   NEW=TREE OUT=NEW-FOLDER TEXT=long.txt turn.sh
set -euo pipefail
new=${NEW:?} out=${OUT:?} text=${TEXT:?}
model=/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
mkdir "$out"
cd "$new/modules/apple-m5-pro/qwen4/compute"
git log -1 --format='tree %H %s'
sysctl vm.swapusage
cargo build --release --locked --example plain_step --example prompt_attention_time
{
    cargo test --release --locked --test choice -- --nocapture near_scores the_matrix_units_leave
    cargo test --release --locked --lib the_rows_of_a_chunk
    cargo test --release --locked --test prompt rows_that_choose_their
} 2>&1 | tee "$out/tests.log"
step() { cargo run --release --locked --example plain_step -- "$model" prompt "$text" "$@"; }
step --visits 1 --arms stages,stages+rounded_blocks,stages+sifted_blocks --tokens 99000 | tee "$out/stages.tsv"
cargo run --release --locked --example prompt_attention_time -- 2 0.5 4,11,12,13,14,15,16 32000 100000 | tee "$out/made.csv"
sysctl vm.swapusage
