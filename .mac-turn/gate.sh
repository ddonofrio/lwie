#!/bin/bash
# The usual fidelity gate of the joined tree. Usage: gate.sh COMMIT
# Run it in the worktree ~/lwie-joined, which has to be clean and at COMMIT. It reads the four texts
# of the reference by the prompt pass and in passes of 8 rows and of 1, and keeps the reports only.
set -uo pipefail
tree=$PWD commit=$1 out=$HOME/lwie-joined-results/$1/gate
model=/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
own=$tree/benchmarks/results/qwen4-splash-baseline/reference
reference=/Users/diego/code/lwie/.build/qwen4-fidelity-evidence/run-4
python=${PYTHON:-$HOME/lwie-comparison-tools/bin/python3}
[ "$(git rev-parse HEAD)" = "$commit" ] && [ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "The worktree is not clean at $commit"; exit 1; }
ls -d "$model" "$reference" "$own/own.json" "$own/sequences.txt" "$python" > /dev/null || exit 1
if pgrep -xl 'splash|lwied|serve-native|llama-server'; then echo "An engine runs: ask its thread, stop nothing"; exit 1; fi
mkdir "$out" || exit 1
state() { date -u +%H:%M:%S; sysctl vm.swapusage; df -g "$HOME" | tail -1; }
state
cd modules/apple-m5-pro/qwen4/compute && cargo build --release --locked --example plain_step 2>&1 | tail -1 || exit 1
failed=0
score() {
    local name=$1; shift
    [ "$(df -g "$out" | awk 'NR==2{print $4}')" -ge 10 ] || { echo "Less than 10 GiB free"; exit 1; }
    target/release/examples/plain_step "$model" score "$own/sequences.txt" "$out/$name" --prompts 49,38,42,43 "$@" > "$out/$name.txt" 2> "$out/$name.err" || { echo "$name: score failed"; tail -5 "$out/$name.err"; failed=1; }
    "$python" "$tree/benchmarks/fidelity.py" compare "$reference" "$out/$name" --own "$own/own.json" > "$out/$name.json"
    local status=$?
    [ $status = 0 ] || failed=1
    echo "== $name: comparison exit $status, $(date -u +%H:%M:%S)"
    cat "$out/$name.json"; grep -i footprint "$out/$name.err"
    # The dump of this run, several GB.
    rm -r "${out:?}/$name"
}
score prompt-pass --chunks
score rows-8 --rows 8
score rows-1 --rows 1
state
[ $failed = 0 ] && echo "GATE PASSES" || echo "GATE FAILS"
exit $failed
