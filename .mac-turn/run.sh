#!/bin/bash
# The run of issue 95 on the Mac, step by step. It lies in the tools' worktree, two folders above.
#   run.sh build | trial | details | forms | stage NAME... | fidelity | report | status
# MODULE = usual or joined, the build of the module that LWIE loads. A file OUT/run/stop ends a series after a process.
# This is a file because the comparison refuses to start beside a command line that names LWIE's service.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tools=$(dirname "$here")
repo=/Users/diego/code/lwie
work=$HOME/lwie-versus-next
tree=283ae76199ca376e98a5ca3a547b25dd891a1ef7
out=$HOME/lwie-versus-night
bin=$out/bin
splash=/Users/diego/code/splash
model=$splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
draft=$repo/.build/qwen4-drafts-evidence/incoai
fidelity=$repo/.build/qwen4-fidelity-evidence
uses=$HOME/lwie-versus-trial/expert-uses
prompts=$HOME/lwie-versus-trial/prompts.json
long=$HOME/lwie-prompt-results/turn-1/long.txt
results=$tools/benchmarks/results/qwen4-m5-pro
module=${MODULE:-usual}
export PATH=$repo/.build/qwen4-drafts-evidence/venv/bin:$PATH PYTHONPATH=$tools/benchmarks:$here PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out"
versus() {  # FOLDER PLAN [--stages ...]
    folder=$1 plan=$2; shift 2
    python3 -B -m tools.versus run "$out/$folder" --plan "$results/$plan.json" --prompts "$prompts" "$results/edits.json" --splash "$splash" \
        --lwied "$bin/lwied" --module "$bin/$module.dylib" --model "$model" --set prefix_snapshots=0 --set "draft=$draft" --uses "$uses" "$@"
}
step=${1:?see the top of this file}; shift
echo "== $step $* ($module) $(date -u +%H:%M:%S)"
case "$step" in
build)
    git -C "$work" status --porcelain --untracked-files=no | grep . && { echo "$work has changes"; exit 1; }
    git -C "$work" checkout -q --detach "$tree"
    options=modules/apple-m5-pro/qwen4/compute/src/prompt/mod.rs
    mkdir -p "$bin"
    trap 'git -C "$work" checkout -- "$options"' EXIT
    build() { (cd "$work" && cargo build --release --locked -p lwied -p lwie-module-qwen4) && cp "$work/target/release/liblwie_module_qwen4.dylib" "$bin/$1.dylib"; }
    sed -i "" "s/forms: Forms::BEST, checks/forms: Forms::BEST | Forms::STATE_JOINED, checks/" "$work/$options"
    [ "$(git -C "$work" diff --numstat | cut -f1)" = 1 ] || { echo "the form was not switched on"; exit 1; }
    build joined
    git -C "$work" checkout -- "$options"
    touch "$work/$options"
    build usual
    if cmp -s "$bin/usual.dylib" "$bin/joined.dylib"; then echo "both builds are the same"; exit 1; fi
    cp "$work/target/release/lwied" "$bin/lwied"
    (cd "$work/modules/apple-m5-pro/qwen4/compute" && cargo build --release --locked --example plain_step)
    cp "$work/modules/apple-m5-pro/qwen4/compute/target/release/examples/plain_step" "$bin/plain_step"
    rm -rf "$work/target" "$work/modules/apple-m5-pro/qwen4/compute/target"  # This step built both
    shasum -a 256 "$bin"/*; ls -l "$uses" "$prompts" "$long" "$fidelity/run-4/texts.json"; df -g "$HOME" | tail -1; sysctl vm.swapusage ;;
trial) versus trial trial ;;
details) python3 -B "$here/details.py" "$out/details" --lwied "$bin/lwied" --module "$bin/usual.dylib" --model "$model" --prompts "$prompts" --set prefix_snapshots=0 --set "draft=$draft" ;;
forms)
    mkdir -p "$out/forms"
    arms=best,-grouped,-near_blocks,-mixes-mixonce,-state_sums,+state_joined,staged-48-2,staged-48-2-subnormal,again
    python3 -B -m tools.steady run "$out/forms" forms -- /bin/bash -c '"$0" "$@" > '"$out"'/forms/forms.tsv' "$bin/plain_step" "$model" prompt "$long" --tokens 4000,32000 --arms "$arms" --visits 4
    python3 -B "$here/forms.py" "$out/forms/forms.tsv" ;;
stage) versus run plan --stages "$@" ;;
fidelity)
    python3 -B -m tools.versus fidelity "$out/run" --reference "$fidelity/run-4" --own "$tools/benchmarks/results/qwen4-splash-baseline/reference/own.json" \
        --program "$bin/plain_step" --model "$model" ;;
report)
    python3 -B -m tools.versus report "$out/run" --plan "$results/plan.json" --bets "$results/bets.json" --to "$out/report" || true ;;
status)
    tail -3 "$out/run/visits.jsonl" 2> /dev/null | cut -c1-200 || true ;;
*) echo "No step $step"; exit 1 ;;
esac
echo "== $step ended $(date -u +%H:%M:%S)"
