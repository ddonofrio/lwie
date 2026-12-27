#!/bin/bash
# turn.sh build | tests | times.  Memory of Qwen4 within 1 GB of Splash's. It deletes nothing.
set -euo pipefail
work=$(cd "$(dirname "$0")/.." && pwd); out=$HOME/lwie-memory-results; mkdir -p "$out"
model=/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
draft=/Users/diego/code/lwie/.build/qwen4-drafts-evidence/incoai
prompts=/Users/diego/code/lwie/.build/qwen4-baseline-evidence/prompts.json
engine=$work/modules/apple-m5-pro/qwen4/compute
unset LWIE_PROFILE_DIR; export LWIE_MODULE_PATH=$work/target/release/liblwie_module_qwen4.dylib LWIE_HOME=$out/home; install -d -m 700 "$LWIE_HOME"
if pgrep -xl 'splash|lwied|speculate|turns|plain_step'; then echo 'Another engine runs'; exit 1; fi
{ date -u; sysctl vm.swapusage; df -g "$HOME" | tail -1; } | tee -a "$out/conditions.txt"
case "$1" in
build)
  (cd "$work" && cargo build --release --locked -p lwie-module-qwen4 && cargo build --release --locked -p lwie --example turns)
  (cd "$engine" && cargo test --release --locked --no-run --test prompt --test draft_run --test prefix --test speculation_device)
  python3 -c 'import json,sys; json.dump({"draft":sys.argv[1]}, open(sys.argv[2],"w"))' "$draft" "$out/settings.json"
  git -C "$work" rev-parse HEAD | tee "$out/commit.txt" ;;
tests)
  cd "$engine"; (cargo test --release --locked --test prompt a_streamed -- --test-threads=1
  cargo test --release --locked --test draft_run --test speculation_device --test prefix -- --test-threads=1) 2>&1 | tee "$out/tests.log" | grep -E '^test |panicked|^error|differ' ;;
times)
  export PYTHONPATH=$work/benchmarks PYTHONDONTWRITEBYTECODE=1
  python3 "$work/benchmarks/results/qwen4-prefix-reuse/steady_turns.py" "$out/times-$(date +%H%M)" generate "$work/target/release/examples/turns" "$model" "$prompts" "$out/settings.json" "${CELLS:-code,code-32k:13178,code-32k}" "${ROUNDS:-2}" "${ARMS:-0mM Mm0 m0M M0m}" 2>&1 | tee "$out/times.txt" ;;
esac
