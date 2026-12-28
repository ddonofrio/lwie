#!/bin/bash
# The long conversation that was read again whole, before and after the repair of `take_tokens`.
#   turn.sh build   the module, the program `turns` and the tests of `prefix` of this tree
#   turn.sh run     the tests, then one process with the module of main and one with this tree's
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tree=$(dirname "$here")
before=$HOME/lwie-long-beside/bin/module.dylib  # built at 47356e38, the files of main at 09458bcf
out=$HOME/lwie-joined-results/early-reply
model=$HOME/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
draft=$HOME/code/lwie/.build/qwen4-drafts-evidence/incoai
mkdir -p "$out"; unset LWIE_PROFILE_DIR; export LWIE_HOME=$out/home; install -d -m 700 "$LWIE_HOME"
echo "== $1 $(date -u +%H:%M:%S)"
case "$1" in
build)
    cd "$tree"; ls -l "$before"
    cargo build --release --locked -p lwie-module-qwen4
    cargo build --release --locked -p lwie --example turns
    (cd modules/apple-m5-pro/qwen4/compute && cargo test --release --locked --no-run --test prefix)
    printf '{"draft":"%s"}' "$draft" > "$out/settings.json" ;;
run)
    (cd "$tree/modules/apple-m5-pro/qwen4/compute" && cargo test --release --locked --test prefix -- --test-threads=1 2>&1 | tee "$out/tests.log" | grep -E '^test |panicked|error')
    export PYTHONPATH=$tree/benchmarks:$tree/benchmarks/results/qwen4-prefix-reuse PYTHONDONTWRITEBYTECODE=1
    run=$out/run-$(date +%H%M); mkdir "$run"
    for visit in 1-before 2-after; do
        module=$tree/target/release/liblwie_module_qwen4.dylib; [[ $visit = *before ]] && module=$before
        LWIE_MODULE_PATH=$module python3 -B "$here/one.py" "$run/$visit" "$tree/target/release/examples/turns" "$model" "$here/split.json" "$out/settings.json"
    done ;;
esac
echo "== $1 ended $(date -u +%H:%M:%S)"
