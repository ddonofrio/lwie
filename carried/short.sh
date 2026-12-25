#!/bin/bash
# First timing of short prompts, issues 183 and 184. Start it from this file: a shell command that names
# the service counts as another engine and is refused.
#   OUT=NEW-FOLDER STEP=plain_step-BINARY short.sh engine      2 min: one engine, by length and by stage
#   OUT=... WORK=JOINED-TREE short.sh servers                  about 11 min: LWIE and Splash through their servers
# WORK is a built tree of the joined engine (lwied and the Qwen4 module), as for issue 95's long prompts.
set -euo pipefail
out=${OUT:?a new folder}
own=$(cd "$(dirname "$0")" && pwd)
repo=/Users/diego/code/lwie
tools=$HOME/lwie-versus-tools
splash=/Users/diego/code/splash
model=$splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
long=$HOME/lwie-prompt-results/turn-1/long.txt
export PATH=$repo/.build/qwen4-drafts-evidence/venv/bin:$PATH PYTHONPATH=$tools/benchmarks
mkdir -p "$out"
sysctl vm.swapusage
case "${1:?see the top of this file}" in
engine)
    # The last token is a plain step, so each length is one more than the rows of the pass.
    "${STEP:?}" "$model" prompt "$long" \
        --tokens 17,33,65,129,257,513,1025,2049 --arms best,stages --visits 6 > "$out/engine.tsv" 2> "$out/engine.err"
    "$STEP" "$model" prompt "$long" \
        --tokens 17,33 --arms best,steps --visits 2 > "$out/steps.tsv" 2>> "$out/engine.err"
    "$STEP" "$model" prompt "$long" \
        --tokens 17,33,65,129,257 --arms best,tiles-16,tiles-32,tiles-64 --visits 4 > "$out/tiles.tsv" 2>> "$out/engine.err"
    grep -v '^#' "$out/engine.tsv" | cut -f1-8,10 ;;
servers)
    work=${WORK:?}
    git -C "$tools" cat-file -e ebb5aff3ab8ab1d76324ed4514586ad6136f5342 && git -C "$tools" checkout --detach ebb5aff3ab8ab1d76324ed4514586ad6136f5342
    git -C "$work" log -1 --format='tree %H %s'
    ls "$work/target/release/lwied" "$work/target/release/liblwie_module_qwen4.dylib"
    if [ ! -f "$out/prompts.json" ]; then
        if pgrep -xl 'splash|lwied'; then echo 'Another engine runs'; exit 1; fi
        (cd "$splash" && exec ./serve.sh) > "$out/prompts-splash.log" 2>&1 &
        server=$!
        trap 'kill $server 2> /dev/null || true' EXIT
        until curl -fs http://127.0.0.1:8123/v1/models > /dev/null 2>&1; do kill -0 $server; sleep 1; done
        python3 -B "$own/prompts.py" "$out/prompts.json" "$own/short.json" "$tools"
        kill -INT $server; wait $server || true
        trap - EXIT
        while pgrep -x splash > /dev/null; do sleep 1; done
    fi
    time python3 -B -m tools.versus run "$out/run" --plan "$own/short.json" --prompts "$out/prompts.json" --splash "$splash" \
        --lwied "$work/target/release/lwied" --module "$work/target/release/liblwie_module_qwen4.dylib" --model "$model" \
        --set prefix_snapshots=0 --set "draft=$repo/.build/qwen4-drafts-evidence/incoai"
    python3 -B "$own/summary.py" "$out/run" | tee "$out/servers.tsv" ;;
*) echo "No step $1"; exit 1 ;;
esac
sysctl vm.swapusage
