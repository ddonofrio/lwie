#!/bin/bash
# steady.py and steady.c lie beside this file.   ORDER="lwie splash" BUILT=DIR OUT=NEW-FOLDER bash run_confirm.sh
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd); built=${BUILT:?}; out=${OUT:?}
repo=/Users/diego/code/lwie; tools=$HOME/lwie-versus-tools; engine=/Users/diego/code/splash
export PATH=$repo/.build/qwen4-drafts-evidence/venv/bin:$PATH PYTHONPATH=$tools/benchmarks PYTHONDONTWRITEBYTECODE=1
python3 -B "$here/confirm.py" "$out" --order "${ORDER:?}" ${EXTRA:-} --lwied "$built/lwied" --module "$built/usual.dylib" --splash "$engine" \
  --model "$engine/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" --prompts "$HOME/lwie-versus-trial/prompts.json" --draft "$repo/.build/qwen4-drafts-evidence/incoai" | tee "$out.txt"
