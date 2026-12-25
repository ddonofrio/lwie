#!/bin/bash
# First token of long prompts: Splash, LWIE, and LWIE with `state_joined` on (off by default). About 23 minutes with the builds.
# The comparison tool looks for other running engines by their command lines and stops if it finds one.
# A shell whose command line names the service looks like one to it, so this is a file.
#   WORK=TREE TREE=COMMIT OUT=NEW-FOLDER bash run.sh
# TREE is checked out in WORK, built twice, and left as it was committed.
set -euo pipefail
work=${WORK:?a worktree of the joined engine}
tree=${TREE:?the commit to measure}
out=${OUT:?a new folder}
here=$(cd "$(dirname "$0")" && pwd)
repo=/Users/diego/code/lwie
tools=$HOME/lwie-versus-tools
splash=/Users/diego/code/splash
export PATH=$repo/.build/qwen4-drafts-evidence/venv/bin:$PATH PYTHONPATH=$tools/benchmarks
git -C "$tools" checkout --detach "${TOOLS:-dbe8e807d}"
[ -d "$work" ] || git -C "$repo" worktree add --detach "$work" "$tree"
[ -z "$(git -C "$work" status --porcelain --untracked-files=no)" ] || { echo "$work has changes"; exit 1; }
# The trees that read the rows of new texts ahead (issue 201), the newest first. The first whose device tests pass is measured, or else TREE.
git -C "$repo" fetch origin claude/qwen4-prompt-rows-179822716122300 claude/qwen4-prompt-rows-early-179822883120552
bundle() { git -C "$repo" show "$1:.mac-turn/$2.bundle" > "/tmp/$2.bundle" && git -C "$repo" fetch "/tmp/$2.bundle" "$2"; }
bundle aa936dca376301ee3ca969c16060cf760b5e69fa joined-rows
bundle ce577f6bfcdb5790a03348b718499d631ef46eab joined-rows-2
passes() {  # COMMIT TEST...
    git -C "$work" checkout --detach "$1" || return 1
    shift
    (cd "$work/modules/apple-m5-pro/qwen4/compute" && cargo test --release --locked $(printf ' --test %s' "$@"))
}
if passes 57facddb079a8731ded13cd3b4098162f0b352e2 prompt prefix expert_slots long; then tree=57facddb079a8731ded13cd3b4098162f0b352e2
elif echo "THE DEVICE TESTS FAIL AT 57facddb" && passes 8a352a3f7ac84d88a83091d0e004c5b94988c79c prompt; then tree=8a352a3f7ac84d88a83091d0e004c5b94988c79c
else echo "THE DEVICE TESTS FAIL AT 8a352a3f TOO, so $tree is measured"; fi
git -C "$work" checkout --detach "$tree"
mkdir -p "$out"
options=modules/apple-m5-pro/qwen4/compute/src/prompt/mod.rs
build() { (cd "$work" && cargo build --release --locked -p lwied -p lwie-module-qwen4) && cp "$work/target/release/liblwie_module_qwen4.dylib" "$out/$1.dylib"; }
trap 'git -C "$work" checkout -- "$options"' EXIT
sed -i "" "s/forms: Forms::BEST, checks/forms: Forms::BEST | Forms::STATE_JOINED, checks/" "$work/$options"
git -C "$work" diff --stat | tee "$out/joined.txt"
[ "$(git -C "$work" diff --numstat | cut -f1)" = 1 ] || { echo "the form was not switched on"; exit 1; }
build joined
git -C "$work" checkout -- "$options"
touch "$work/$options"
build usual
if cmp -s "$out/usual.dylib" "$out/joined.dylib"; then echo "both builds are the same"; exit 1; fi
cp "$work/target/release/lwied" "$out/lwied"
rm -rf "$work/target" "$work/modules/apple-m5-pro/qwen4/compute/target"  # This script built it. Splash gives up slots when little disk is free
# Two threads delete old dumps of theirs today. Nothing is timed before that ends, or after ten minutes.
for _ in $(seq 60); do
    if [ "$(df -g "$HOME" | awk 'NR==2 {print $4}')" -ge 17 ] && [ ! -e "$HOME/lwie-long-results/splash-32k-1024" ]; then break; fi
    sleep 10
done
df -g "$HOME" | tail -1
python3 -B "$here/plan.py" "$tools/benchmarks/results/qwen4-m5-pro/long-prompts.json" "$out/three-arms.json"
python3 -B "$here/plan.py" "$tools/benchmarks/results/qwen4-m5-pro/long-prompts.json" "$out/alone.json" alone
sysctl vm.swapusage
session() {  # FOLDER PLAN
    python3 -B "$here/arms.py" "$out/joined.dylib" "$out/texts.json" "${LIMIT:-1080}" run "$out/$1" --plan "$out/$2" --prompts "$HOME/lwie-versus-trial/prompts.json" --splash "$splash" \
        --lwied "$out/lwied" --module "$out/usual.dylib" \
        --model "$splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
        --set prefix_snapshots=0 --set "draft=$repo/.build/qwen4-drafts-evidence/incoai"
}
folder=run
if ! session run three-arms.json; then
    grep -h '"failed"' "$out/run/processes.jsonl" | tail -1 | cut -c1-600
    # Only a Splash without its usual slots is an expected end. LWIE then runs against itself.
    grep -h '"failed"' "$out/run/processes.jsonl" | tail -1 | grep -q 'slots and not 6614' || exit 1
    folder=alone
    session alone alone.json
fi
sysctl vm.swapusage
python3 -B "$here/report.py" "$out/$folder" | tee "$out/table.md"
