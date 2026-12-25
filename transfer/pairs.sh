#!/bin/bash
# Issue 90, after the review: two children and Splash's ranges beside the default, on
# three texts. 32 visits a text and arm, about 38 minutes. `code-new` is left out: its
# replies spread by 10%, so it would double the error of the mean.
# Expected error of the mean of three texts, from the 12 visits of the comparison: 0.5%,
# so 2% shows at four errors. Rule fixed before the run: a default changes only if the
# 95% interval over the three texts leaves out 1 and no text by itself says the opposite.
# Otherwise the default stays, and the interval bounds what it can cost.
set -euo pipefail
work=${WORK:?} out=${OUT:?}
model=/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
draft=/Users/diego/code/lwie/.build/qwen4-drafts-evidence/incoai
here=$(cd "$(dirname "$0")" && pwd)
if pgrep -x 'splash|lwied'; then echo 'Stop Splash and lwied first'; exit 1; fi
mkdir -p "$out"
[ ! -e "$out/pairs.jsonl" ] || { echo "pairs.jsonl exists"; exit 1; }
sed 2d "$HOME/lwie-speculation-results/sequences.txt" > "$out/three.txt"
[ "$(wc -l < "$out/three.txt")" -eq 3 ] || { echo 'three texts expected'; exit 1; }
cd "$work/modules/apple-m5-pro/qwen4/compute"
sysctl vm.swapusage
cargo run --release --locked --example speculate -- "$model" "$draft" "$out/three.txt" 1024 --prompts 49,42,43 --stops 248044,248046 \
    --arms 1x2,1x4,1x4k --visits "${VISITS:-32}" 2>&1 > "$out/pairs.jsonl" | tee "$out/pairs.log"
python3 "$here/pairs.py" "$out/pairs.jsonl"
sysctl vm.swapusage
