#!/bin/bash
# The comparisons of issue 90: compare.sh STEP. Run first-turn.sh build before it.
#   rows      6 min   the time of a pass by its rows, for `Costs::MEASURED`. First on a new tree
#   strict    4 min   temperature 0 against plain steps, with the gaps of the control
#   seeds     2 min   the same seed in two processes, where the replies have to be equal
#   lwie N    3 min   one process of the loop as it is, four visits a prompt, to alternate with Splash
#   splash N  4 min   the same for a Splash server that already runs, with the client of issue 42
#   shapes   15 min   1x4 against one and two children and two cuts of the draft's odds
#   slots     6 min   fewer expert slots, as many as Splash and 587 below the plan of the joined engine (9,375)
#   fidelity  5 min   the recorded passes over the reference texts. Writes 4 GB, so run it after Splash
#   rules    12 min   small modeled gains, only if time is left
set -euo pipefail
repo=/Users/diego/code/lwie
work=${WORK:-$HOME/lwie-speculation}
out=${OUT:-$HOME/lwie-speculation-results/compare}
model=/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
draft=$repo/.build/qwen4-drafts-evidence/incoai
texts=$HOME/lwie-speculation-results/sequences.txt
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
step=${1:?see the top of this file}
if [ "$step" != splash ] && pgrep -x 'splash|lwied'; then echo 'Stop Splash and lwied first'; exit 1; fi
cd "$work/modules/apple-m5-pro/qwen4/compute"
speculate() { # NAME OPTIONS...
    local name=$1; shift
    if [ -e "$out/$name.jsonl" ]; then echo "$name.jsonl exists"; exit 1; fi
    cargo run --release --locked --example speculate -- "$model" "$draft" "$texts" 1024 \
        --prompts 49,38,42,43 --stops 248044,248046 "$@" 2>&1 > "$out/$name.jsonl" | tee "$out/$name.log"
    python3 "$here/summary.py" "$out/$name.jsonl"
}
sysctl vm.swapusage
case "$step" in
rows)
    cargo run --release --locked --example verify_pass -- "$model" rows "$texts" | tee "$out/rows.tsv"
    # Writes the mean of the two medians of each tree into the table of the loop.
    python3 - "$out/rows.tsv" src/speculation/pace.rs <<'P'
import re, sys
lines = [line.rstrip('\n').split('\t') for line in open(sys.argv[1]) if not line.startswith('#')]
head = next(line for line in lines if line[0] == 'kind')
found = {}
for line in lines:
    if line[0].startswith('tree'):
        found.setdefault(int(line[2]), []).append(float(line[head.index('total')]))
assert sorted(found) == list(range(1, 17)) and all(len(times) == 2 for times in found.values()), found
table = ', '.join(f'{sum(found[rows]) / 2:.2f}' for rows in range(1, 17))
source = open(sys.argv[2]).read()
new, count = re.subn(r'pass: \[12\.9,[^]]*\]', f'pass: [{table}]', source)
assert count == 1, 'the table is not the old one'
open(sys.argv[2], 'w').write(new)
print('Costs::MEASURED.pass:', table)
P
    ;;
strict) speculate strict --arms 1x4+3 --temperature 0 --registers --check ;;
seeds)
    speculate seed-1 --arms 1x4+3r --seed 7
    speculate seed-2 --arms 1x4+3r --seed 7
    python3 - "$out" <<'P'
import json, sys
one, two = ([json.loads(line)['reply'] for line in open(f'{sys.argv[1]}/seed-{run}.jsonl')] for run in (1, 2))
for prompt, pair in enumerate(zip(one, two)):
    same = next((at for at, (a, b) in enumerate(zip(*pair)) if a != b), min(map(len, pair)))
    print(f'prompt {prompt}: equal {pair[0] == pair[1]}, first {same} of {len(pair[0])} and {len(pair[1])} tokens')
P
    ;;
lwie) speculate "lwie-${2:?number}" --arms 1x4+3 --visits 4 ;;
splash)
    cd "$work"
    PYTHONPATH=benchmarks python3 -B -m tools.splash run "$out/splash.jsonl" --prompts "$repo/.build/qwen4-baseline-evidence/prompts.json" \
        --process "splash-${2:?number}" --cells L:code,L:code-new,L:prose,L:prose-new --rounds 4
    PYTHONPATH=benchmarks python3 -B -m tools.splash summary "$out/splash.jsonl"
    ;;
shapes) speculate shapes --arms 1x4,1x2,1x1,0.95x4,0.9x4 --visits 4 ;;
slots)
    speculate slots-6614 --slots 6614 --arms 1x4+3 --visits 4
    speculate slots-8788 --slots 8788 --arms 1x4+3 --visits 4
    ;;
fidelity)
    evidence=$repo/.build/qwen4-fidelity-evidence
    cat "$out"/lwie-*.jsonl > "$out/passes.jsonl"
    [ -e "$out/choices.txt" ] || python3 "$work/benchmarks/fidelity.py" choices "$evidence/${REFERENCE:-run-4}" "$out/choices.txt"
    cargo run --release --locked --example plain_step -- "$model" score "$texts" "$out/scores" --prompts 49,38,42,43 \
        --passes "$out/passes.jsonl" --choices "$out/choices.txt" | tee "$out/fidelity.log"
    python3 "$work/benchmarks/fidelity.py" compare "$evidence/${REFERENCE:-run-4}" "$out/scores" --own "$work/benchmarks/results/qwen4-splash-baseline/reference/own.json" | tee "$out/fidelity.txt"
    ;;
rules) speculate rules --arms 1x4,1x4s,1x4r,1x4k --visits 4 ;;
*) echo "No step $step"; exit 1 ;;
esac
sysctl vm.swapusage
