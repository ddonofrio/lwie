#!/bin/bash
# The start of one text read alone and in a longer prompt: 33,024 tokens in chunks of 1,984 rows,
# and 36,000 in chunks of 2,048. Every row has to choose the same experts. About 2 minutes.
#   NEW=TREE OUT=NEW-FOLDER cuts.sh
set -euo pipefail
new=${NEW:?} out=${OUT:?}
model=/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
recorded=$HOME/lwie-expert-store-results/issue-190
text=$recorded/code100k/sequences.txt
mkdir "$out"
cd "$new/modules/apple-m5-pro/qwen4/compute"
git log -1 --format='tree %H %s'
cargo build --release --locked --example plain_step
for most in 33024 36000; do
    cargo run --release --locked --example plain_step -- "$model" routes "$text" "$out/$most" --most $most
done
/Users/diego/code/lwie/.build/qwen4-drafts-evidence/venv/bin/python3 - "$out" "$recorded" <<'P'
import sys
import numpy
from pathlib import Path
ROWS = 33024

def read(folder, index=0):
    texts = [line.split() for line in open(folder / "sequences.txt")]
    experts = numpy.fromfile(folder / "experts.u16", "<u2")
    width = len(experts) // sum(map(len, texts))
    start = sum(map(len, texts[:index]))
    return texts[index][:ROWS], experts.reshape(-1, width)[start:start + ROWS]

def compare(name, one, two):
    if one[0] != two[0]:
        return print(name, "other tokens")
    different = one[1] != two[1]
    rows = different.any(1).nonzero()[0]
    print(name, f"{len(rows)} of {ROWS} rows differ, {different.mean():.4%} of the choices in their places",
          f"first row {rows[0]}, first place {different[rows[0]].nonzero()[0][0]} of {different.shape[1]}" if len(rows) else "")

out, recorded = map(Path, sys.argv[1:])
alone = read(out / "33024")
compare("after the repair:", alone, read(out / "36000"))
long = read(recorded / "code100k")
for index in range(3):
    compare(f"before it, text {index}:", read(recorded / "32k", index), long)
P
rm "$out"/*/experts.u16
