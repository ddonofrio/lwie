#!/bin/bash
# The run of issue 95 on the Mac, step by step. It lies in the tools' worktree, two folders above.
#   run.sh build | trial | details | forms | stage NAME... | again NAME STAGE CELL... | fidelity | report [NAME] | swap | status
# MODULE = usual or joined, the build of the module that LWIE loads. A tree with `state_joined` on has only usual. A file OUT/run/stop ends a series after a process.
# This is a file because the comparison refuses to start beside a command line that names LWIE's service.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tools=$(dirname "$here")
repo=/Users/diego/code/lwie
work=$HOME/lwie-versus-next
tree=${TREE:-283ae76199ca376e98a5ca3a547b25dd891a1ef7}  # Only `build` reads it. It has to be in the Mac's clone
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
    [ -f "$plan" ] || plan=$results/$plan.json
    python3 -B -m tools.versus run "$out/$folder" --plan "$plan" --prompts "$prompts" "$results/edits.json" --splash "$splash" \
        --lwied "$bin/lwied" --module "$bin/$module.dylib" --model "$model" --set prefix_snapshots=0 --set "draft=$draft" --uses "$uses" "$@"
}
step=${1:?see the top of this file}; shift
echo "== $step $* ($module) $(date -u +%H:%M:%S)"
swap() { echo "$(date -u +%H:%M:%S) $step $1 $(sysctl -n vm.swapusage)" | tee -a "$out/swap.txt"; }
swap before
case "$step" in
build)
    git -C "$work" status --porcelain --untracked-files=no | grep . && { echo "$work has changes"; exit 1; }
    git -C "$work" checkout -q --detach "$tree"
    options=modules/apple-m5-pro/qwen4/compute/src/prompt/mod.rs
    mkdir -p "$bin"
    trap 'git -C "$work" checkout -- "$options"' EXIT
    build() { (cd "$work" && cargo build --release --locked -p lwied -p lwie-module-qwen4) && cp "$work/target/release/liblwie_module_qwen4.dylib" "$bin/$1.dylib"; }
    joined=
    grep -q "STATE_JOINED.0" <(sed -n "/const BEST: Self/,/);/p" "$work/${options%mod.rs}forms.rs") && joined=on
    echo "state_joined in the tree: ${joined:-off}"
    if [ -z "$joined" ]; then
        sed -i "" "s/forms: Forms::BEST, checks/forms: Forms::BEST | Forms::STATE_JOINED, checks/" "$work/$options"
        [ "$(git -C "$work" diff --numstat | cut -f1)" = 1 ] || { echo "the form was not switched on"; exit 1; }
        build joined
        git -C "$work" checkout -- "$options"
        touch "$work/$options"
    fi
    build usual
    git -C "$work" log -1 --format=%H > "$bin/tree"; echo "${joined:-off}" > "$bin/state_joined"
    if [ -z "$joined" ] && cmp -s "$bin/usual.dylib" "$bin/joined.dylib"; then echo "both builds are the same"; exit 1; fi
    cp "$work/target/release/lwied" "$bin/lwied"
    (cd "$work/modules/apple-m5-pro/qwen4/compute" && cargo build --release --locked --example plain_step)
    cp "$work/modules/apple-m5-pro/qwen4/compute/target/release/examples/plain_step" "$bin/plain_step"
    rm -rf "$work/target" "$work/modules/apple-m5-pro/qwen4/compute/target"  # This step built both
    shasum -a 256 "$bin"/*; ls -l "$uses" "$prompts" "$long" "$fidelity/run-4/texts.json"; df -g "$HOME" | tail -1; sysctl vm.swapusage ;;
trial) versus trial trial ;;
details) python3 -B "$here/details.py" "$out/details" --lwied "$bin/lwied" --module "$bin/usual.dylib" --model "$model" --prompts "$prompts" --set prefix_snapshots=0 --set "draft=$draft" ;;
forms)
    mkdir -p "$out/forms"
    other=-state_sums,+state_joined
    [ "$(cat "$bin/state_joined")" = off ] || other=-state_joined  # `state_sums` changes nothing beside it
    grep -q "\"router_shared\"" "$work/modules/apple-m5-pro/qwen4/compute/src/prompt/forms.rs" && other=$other,-router_shared
    arms=best,-grouped,-near_blocks,-mixes-mixonce,$other,staged-48-2,staged-48-2-subnormal,again
    python3 -B -m tools.steady run "$out/forms" forms -- /bin/bash -c '"$0" "$@" > '"$out"'/forms/forms.tsv' "$bin/plain_step" "$model" prompt "$long" --tokens 4000,32000 --arms "$arms" --visits 4
    python3 -B "$here/forms.py" "$out/forms/forms.tsv" ;;
stage) versus run plan --stages "$@" ;;
again)  # The points where LWIE was behind, in a folder of their own: `again again-1 depth D:code-100k`. In `main` name the cell before too
    name=$1 one=$2; shift 2
    python3 - "$results/plan.json" "$out/$name.plan.json" "$one" "$@" <<'END'
import json, sys
source, target, stage, *cells = sys.argv[1:]
plan = json.load(open(source))
own = plan["stages"][stage]
if missing := set(cells) - set(own["cells"]):
    sys.exit(f"{stage} has no {', '.join(sorted(missing))}")
own["cells"] = [cell for cell in own["cells"] if cell in cells]
plan["stages"] = {stage: own}
plan.pop("extension")
json.dump(plan, open(target, "w"), indent=2)
END
    versus "$name" "$out/$name.plan.json" ;;
fidelity)
    python3 -B -m tools.versus fidelity "$out/run" --reference "$fidelity/run-4" --own "$tools/benchmarks/results/qwen4-splash-baseline/reference/own.json" \
        --program "$bin/plain_step" --model "$model" ;;
report)
    name=${1:-run}
    python3 -B -m tools.versus report "$out/$name" --plan "$out/$name/plan.json" --bets "$results/bets.json" --to "$out/report-$name" || true ;;
swap) python3 -B "$here/swap.py" "$out"/{trial,details,run}/processes.jsonl ;;
status)
    tail -3 "$out/run/visits.jsonl" 2> /dev/null | cut -c1-200 || true ;;
*) echo "No step $step"; exit 1 ;;
esac
swap after
echo "== $step ended $(date -u +%H:%M:%S)"
