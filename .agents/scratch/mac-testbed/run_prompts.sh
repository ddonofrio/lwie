#!/bin/bash
# Builds the sensor program and starts prompts.py. BUILT = a folder with lwied and usual.dylib.   BUILT=DIR OUT=NEW-FOLDER bash run_prompts.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); built=${BUILT:?}; out=${OUT:?}
repo=/Users/diego/code/lwie; tools=$HOME/lwie-versus-tools; engine=/Users/diego/code/splash
export PATH=$repo/.build/qwen4-drafts-evidence/venv/bin:$PATH PYTHONPATH=$tools/benchmarks:$here PYTHONDONTWRITEBYTECODE=1
clang -O2 -o "$here/smc" "$here/smc.c" -framework IOKit -framework CoreFoundation; cp "$here/smc" "$here/smcfan"
python3 -B "$here/prompts.py" "$out" --lwied "$built/lwied" --module "$built/usual.dylib" --splash "$engine" \
  --model "$engine/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" --prompts "$HOME/lwie-versus-trial/prompts.json" \
  --draft "$repo/.build/qwen4-drafts-evidence/incoai" --minutes "${MINUTES:-80}" ${EXTRA:-}
python3 -B "$here/look_prompts.py" "$out" | tee "$out/table.tsv"
