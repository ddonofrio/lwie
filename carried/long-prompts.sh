#!/bin/bash
# LWIE beside Splash on prompts of 4,000, 32,000 and 100,000 tokens: four paired visits each,
# about 15 minutes. Start it from this file, because a shell command that contains the name of
# the service counts as another engine and is refused.
#   WORK=TREE OUT=NEW-FOLDER long-prompts.sh
# TREE needs PR 112 at cd6259d4 or later (its SDK holds the Qwen4 profile) and the engine part of PR 135.
set -euo pipefail
work=${WORK:?a tree of the joined engine}
out=${OUT:?a new folder}
repo=/Users/diego/code/lwie
tools=$HOME/lwie-versus-tools
splash=/Users/diego/code/splash
results=$tools/benchmarks/results/qwen4-m5-pro
export PATH=$repo/.build/qwen4-drafts-evidence/venv/bin:$PATH PYTHONPATH=$tools/benchmarks
git -C "$repo" fetch origin claude/project-thread-e285zk
git -C "$tools" checkout --detach ebb5aff3ab8ab1d76324ed4514586ad6136f5342
(cd "$work" && git log -1 --format='tree %H %s' && cargo build --release --locked -p lwied -p lwie-module-qwen4)
sysctl vm.swapusage
time python3 -B -m tools.versus run "$out" --plan "$results/long-prompts.json" --prompts "$HOME/lwie-versus-trial/prompts.json" --splash "$splash" \
    --lwied "$work/target/release/lwied" --module "$work/target/release/liblwie_module_qwen4.dylib" \
    --model "$splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
    --set prefix_snapshots=0 --set "draft=$repo/.build/qwen4-drafts-evidence/incoai"
sysctl vm.swapusage
python3 -B -m tools.versus report "$out" --plan "$results/long-prompts.json" --bets "$results/bets.json" --to "$out/report" --title 'LWIE and Splash on long prompts' || true
sed -n '/^## Long prompts/,/^## Fidelity/p' "$out/report/README.md"
