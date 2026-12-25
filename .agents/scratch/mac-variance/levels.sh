#!/bin/bash
# Why does a whole LWIE process read prompts at one of two speeds? (issue 91, draft PR 195)
# Lead: the slow processes of 25 Dec were the ones that started right after Splash.
# Both engines at 32,000 tokens, each right after Splash and right after LWIE, three times each,
# then after Splash and 180 s idle. Needs the Mac alone. About 30 minutes, and it stops starting blocks after LIMIT seconds.
# Start it from this file: a shell command that names the service is refused by the tool.
#   WORK=TREE OUT=NEW-FOLDER bash levels.sh          (same TREE as issue-95/long-prompts.sh)
set -euo pipefail
work=${WORK:?a tree of the joined engine}
out=${OUT:?a new folder}
limit=${LIMIT:-1500}
here=$(cd "$(dirname "$0")" && pwd)
repo=/Users/diego/code/lwie
tools=$HOME/lwie-versus-tools
splash=/Users/diego/code/splash
results=$tools/benchmarks/results/qwen4-m5-pro
export PATH=$repo/.build/qwen4-drafts-evidence/venv/bin:$PATH PYTHONPATH=$tools/benchmarks
mkdir -p "$out"
# 0. No GPU: what the record of 25 Dec already says about its two levels.
python3 -B "$here/levels_report.py" "$HOME/lwie-versus-long-2" > "$out/earlier-run.txt" 2>&1 || true
cat "$out/earlier-run.txt"
git -C "$tools" checkout --detach 1644bb6abc443008fc63032ed605bd74db30bf1f
(cd "$work" && git log -1 --format='tree %H %s' && cargo build --release --locked -p lwied -p lwie-module-qwen4)
python3 -B - "$results/long-prompts.json" "$out/levels-plan.json" <<'PY'
import json, sys
plan = json.load(open(sys.argv[1]))
cells = ["D:code-4k", "D:code-32k"]  # the 4,000-token prompt is the warm-up and a short second point
stage = lambda *p: {"processes": list(p), "cells": cells, "rounds": 1, "rotate": False}
plan["stages"] = {"w": stage("splash", "lwie"),  # absorbs the first-process checks of each engine
                  # every order three times: Splash and LWIE, each after Splash and after LWIE
                  "m": stage(*"splash lwie lwie splash splash lwie lwie splash splash lwie lwie splash".split()),
                  # the same after 180 s idle: LWIE after Splash, Splash after Splash, LWIE after Splash
                  "p1": stage("splash"), "p2": stage("lwie", "splash"), "p3": stage("splash"), "p4": stage("lwie")}
json.dump(plan, open(sys.argv[2], "w"), indent=2)
PY
python3 -B "$here/levels_watch.py" "$out/watch.jsonl" & watch=$!
trap 'kill $watch 2>/dev/null || true' EXIT
began=$SECONDS
go() { python3 -B -m tools.versus run "$out" --plan "$out/levels-plan.json" --prompts "$HOME/lwie-versus-trial/prompts.json" --splash "$splash" \
    --lwied "$work/target/release/lwied" --module "$work/target/release/liblwie_module_qwen4.dylib" \
    --model "$splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
    --set prefix_snapshots=0 --set "draft=$repo/.build/qwen4-drafts-evidence/incoai" --stages "$@"; }
sysctl vm.swapusage
go w
go m
for n in 1 2 3 4; do
  if (( SECONDS - began > limit )); then echo "time limit, stopping before p$n"; break; fi
  if (( n > 1 )); then echo "idle 180 s"; sleep 180; fi
  go "p$n"
done
sysctl vm.swapusage
kill $watch 2>/dev/null || true
python3 -B "$here/levels_report.py" "$out" | tee "$out/levels.txt"
du -sh "$out"
