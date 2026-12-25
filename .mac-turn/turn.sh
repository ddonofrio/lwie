#!/bin/bash
# Issue 198, about 6 minutes: the first token with and without the draft's read before it.
# Start it from this file: a shell command that names the service counts as another engine.
#   OLD=BUILT-TREE NEW=TREE OUT=NEW-FOLDER turn.sh
# OLD is the joined tree 3faf4c52 or aa447a2d, NEW the head of cuts.bundle. The order is old, new, new, old.
set -euo pipefail
old=${OLD:?} new=${NEW:?} out=${OUT:?}
repo=/Users/diego/code/lwie
tools=$HOME/lwie-versus-tools
splash=/Users/diego/code/splash
export PATH=$repo/.build/qwen4-drafts-evidence/venv/bin:$PATH PYTHONPATH=$tools/benchmarks
mkdir "$out"
for work in "$old" "$new"; do
    (cd "$work" && git log -1 --format='tree %H %s' && cargo build --release --locked -p lwied -p lwie-module-qwen4)
done
python3 - "$tools/benchmarks/results/qwen4-m5-pro/long-prompts.json" "$out/plan.json" <<'P'
import json, sys
plan = json.load(open(sys.argv[1]))
plan["tokens"] = 128
plan["free_disk_gib"] = 12
plan["stages"] = {"depth": {"processes": ["lwie"], "cells": ["G:code", "D:code-4k", "D:code-32k", "G:code", "D:code-4k"], "rounds": 1, "rotate": False}}
json.dump(plan, open(sys.argv[2], "w"))
P
sysctl vm.swapusage
turn=0
for arm in old new new old; do
    turn=$((turn + 1)); work=${!arm}
    python3 -B -m tools.versus run "$out/$turn-$arm" --plan "$out/plan.json" --prompts "$HOME/lwie-versus-trial/prompts.json" --splash "$splash" \
        --lwied "$work/target/release/lwied" --module "$work/target/release/liblwie_module_qwen4.dylib" \
        --model "$splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
        --set prefix_snapshots=0 --set "draft=$repo/.build/qwen4-drafts-evidence/incoai"
done
sysctl vm.swapusage
python3 - "$out" <<'P'
import json, pathlib, sys
keys = "prompt_ms", "pass_ms", "step_ms", "draft_window_ms", "session_ms"
print("run", "prompt", "ttft_ms", *keys, sep="\t")
for path in sorted(pathlib.Path(sys.argv[1]).glob("*/visits.jsonl")):
    for line in open(path):
        visit = json.loads(line)
        result = visit.get("result") or {}
        details = {**result, **(result.get("lwie_details") or {})}
        shown = [details.get(key) for key in keys]
        print(path.parent.name, visit.get("prompt"), round(1e3 * visit.get("ttft_s", 0), 1), *(round(one, 1) if one is not None else "-" for one in shown), sep="\t")
P
