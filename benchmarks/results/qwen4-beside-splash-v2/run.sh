#!/bin/bash
# The series of this folder on the Mac mini, step by step. Run it from a worktree of the tools.
#   run.sh check            what the series needs is there. Starts nothing
#   run.sh build COMMIT     lwied, the module and the two programs of the fidelity steps. It removes its build folders, so each build is whole
#   run.sh first            the first process of each engine, which the series keeps
#   run.sh series           the rest. The same command continues a run that stopped
#   run.sh cycles           what LWIE counts for each request, not timed
#   run.sh fidelity         the reference texts through the passes of 16 replies of the loop
#   run.sh long             the fidelity of 12 replies after 32,000 tokens
#   run.sh pack             the raw records in one file, for the report on another machine
#   run.sh clean            what `build` made
# A file OUT/run/stop ends the series after a process.
# This is a file because the comparison refuses to start beside a command line that names LWIE's service.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
tools=$(cd "$here/../../.." && pwd)
repo=${REPO:-$HOME/code/lwie}
work=${WORK:-$HOME/lwie-versus-next}
out=${OUT:-$HOME/lwie-versus-beta}
splash=${SPLASH:-$HOME/code/splash}
before=${LONG_RESULTS:-$HOME/lwie-long-results}  # The texts after 32,000 tokens and Splash's agreement with itself on them
bin=$out/bin
model=$splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
draft=$repo/.build/qwen4-drafts-evidence/incoai
evidence=$repo/.build/qwen4-fidelity-evidence
prompts=${PROMPTS:-$HOME/lwie-versus-trial/prompts.json}
plan=$here/plan.json
results=$tools/benchmarks/results
edits=$results/qwen4-m5-pro/edits.json
own=$results/qwen4-splash-baseline/reference
compute=$work/modules/apple-m5-pro/qwen4/compute
batches="more-1 more-2 more-3"
export PATH=$repo/.build/qwen4-drafts-evidence/venv/bin:$PATH PYTHONPATH=$tools/benchmarks PYTHONDONTWRITEBYTECODE=1
mkdir -p "$out"
versus() {
    local command=$1; shift
    python3 -B -m tools.versus "$command" "$out/run" --plan "$plan" --prompts "$prompts" "$edits" \
        --lwied "$bin/lwied" --module "$bin/module.dylib" --model "$model" --set "draft=$draft" "$@"
}
step=${1:?see the top of this file}; shift
echo "== $step $* $(date -u +%H:%M:%S)"
case "$step" in
check)
    ls -d "$work/.git" "$splash/serve.sh" "$model" "$draft" "$prompts" "$edits" "$plan" "$evidence/run-4/texts.json" "$before/env.sh"
    for batch in $batches; do ls -d "$before/texts/$batch" "$before/scores-$batch/splash.json" "$before/splash-$batch-1024.jsonl"; done
    git -C "$splash/src" log -1 --format='Splash %H'  # `serve.sh` stands beside the repository
    python3 -B - "$plan" "$prompts" "$edits" <<'END'
import json, sys
import tools.new_texts, tools.steady, tools.versus
plan, *files = (json.load(open(name)) for name in sys.argv[1:])
known = set().union(*files, plan["new_texts"])
asked = {cell.split(":")[1] for stage in plan["stages"].values() for cell in (*stage["cells"], *stage.get("discarded", []), stage.get("warm_up", "L:code"))}
need = sum(tokens * count for tokens, count in tools.versus.wanted(plan).values())
found = sum(map(len, tools.new_texts.sources()))
print("python", sys.version.split()[0], "prompts missing:", sorted(asked - known) or "none")
print(f"{found / 1e6:.0f} million characters of source for {need / 1e6:.1f} million tokens, 6 for each are enough")
sys.exit(bool(asked - known) or found < 6 * need)
END
    df -k "$HOME" | tail -1 | awk '{printf "%.1f GiB free, 16 needed\n", $4 / 1048576; exit $4 < 16 * 1048576}'
    sudo -n true && echo "sudo works" ;;
build)
    commit=${1:?the commit}
    git -C "$work" status --porcelain --untracked-files=no | grep . && { echo "$work has changes"; exit 1; }
    git -C "$work" cat-file -e "$commit^{commit}" 2> /dev/null || git -C "$work" fetch -q origin "$commit"
    git -C "$work" checkout -q --detach "$commit"
    mkdir -p "$bin"
    (cd "$work" && cargo build --release --locked -p lwied -p lwie-module-qwen4)
    (cd "$compute" && cargo build --release --locked --example plain_step --example speculate)
    cp "$work/target/release/lwied" "$bin/lwied"
    cp "$work/target/release/liblwie_module_qwen4.dylib" "$bin/module.dylib"
    cp "$compute/target/release/examples/plain_step" "$compute/target/release/examples/speculate" "$bin/"
    git -C "$work" log -1 --format=%H > "$bin/tree"
    rm -rf "$work/target" "$compute/target"  # This step built both
    cat "$bin/tree"; shasum -a 256 "$bin"/* ;;
first) versus run --splash "$splash" --stages depth --first 2 ;;
series) versus run --splash "$splash" ;;
cycles) versus cycles ;;
fidelity)
    # The settings of a served request: its odds, its shape with copied guesses, and its last tokens
    [ -s "$out/replies.jsonl" ] || "$bin/speculate" "$model" "$draft" "$own/sequences.txt" 1024 --prompts 49,38,42,43 \
        --arms 1x4+3 --visits 4 --stops 248044,248046 > "$out/replies.jsonl" 2> "$out/replies.err"
    python3 -B -m tools.versus fidelity "$out/run" --reference "$evidence/run-4" --own "$own/own.json" --passes "$out/replies.jsonl" \
        --program "$bin/plain_step" --model "$model" ;;
long)
    # shellcheck disable=SC1091
    set -a; . "$before/env.sh"; set +a
    export OUT=$out/long FIRST=$before BASE=best FORMS=neither
    mkdir -p "$OUT" "$compute/target/release/examples"
    cp "$bin/plain_step" "$compute/target/release/examples/"
    cd "$compute"
    for batch in $batches; do
        [ -e "$OUT/scores-$batch/whole" ] || "$work/benchmarks/results/qwen4-long-context/run.sh" forms "$batch"
    done
    rm -rf "$compute/target"  # `build` left none
    "$PYTHON" "$results/qwen4-long-context/forms.py" report "$OUT" | tee "$out/fidelity-32k.tsv" ;;
pack)
    cd "$out"
    tar -czf run.tar.gz --exclude run/fidelity/sequences.txt run bin/tree $(ls -d replies.jsonl replies.err fidelity-32k.tsv 2> /dev/null)
    ls -l run.tar.gz ;;
clean) rm -rf "$bin" ;;
*) echo "No step $step"; exit 1 ;;
esac
echo "== $step ended $(date -u +%H:%M:%S)"
