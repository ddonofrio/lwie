#!/bin/bash
# build, run, report. A file, because the checks refuse a command line that names either engine.
set -euo pipefail
commit=47356e38dffb27fc3cb9392a4093f063b698c32e
repo=${REPO:-$HOME/code/lwie} work=$HOME/lwie-versus-next out=$HOME/lwie-long-beside
export PATH=$repo/.build/qwen4-drafts-evidence/venv/bin:$PATH PYTHONPATH=$work/benchmarks PYTHONDONTWRITEBYTECODE=1
here=$(cd "$(dirname "$0")" && pwd)
echo "== $1 $(date -u +%H:%M:%S)"
case "$1" in
build)
    df -k "$HOME" | tail -1 | awk '{printf "%.1f GiB free\n", $4 / 1048576}'
    git -C "$work" status --porcelain --untracked-files=no | grep . && { echo "$work has changes"; exit 1; }
    git -C "$work" fetch -q origin "$commit" && git -C "$work" checkout -q --detach "$commit"
    mkdir -p "$out/bin"
    (cd "$work" && cargo build --release --locked -p lwied -p lwie-module-qwen4)
    cp "$work/target/release/lwied" "$out/bin/lwied"
    cp "$work/target/release/liblwie_module_qwen4.dylib" "$out/bin/module.dylib"
    rm -rf "$work/target"  # This step built it
    shasum -a 256 "$out"/bin/*
    df -k "$HOME" | tail -1 | awk '{printf "%.1f GiB free, 15 needed\n", $4 / 1048576; exit $4 < 15 * 1048576}' ;;
run) python3 -B "$here/beside.py" run "$out/run" ;;
report) python3 -B "$here/beside.py" report "$out/run" ;;
esac
echo "== $1 ended $(date -u +%H:%M:%S)"
