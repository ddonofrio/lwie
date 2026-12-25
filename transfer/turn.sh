#!/bin/bash
# The Mac turn of issue 93: the served Qwen4 against the engine's own program.
#   turn.sh build       before the turn, when nobody measures
#   turn.sh tokenizer   1 min    the tokenizer on the header of the real file
#   turn.sh routes N    3 min    one round of the program, the SDK and HTTP, seed 7. Odd rounds go forth, even ones back
#   turn.sh compare              IDs and rates of all rounds
#   turn.sh repeat      6 min    a seed repeats its reply in a fresh process and after other requests
# WORK is a tree of the joined engine. ARM is the shape of a request with a seed there: 1x4+3r, or 1x4r with
# the load setting lookup at 0. The routes run without the file of expert uses, and
# `repeat` with it, so its fresh processes start from different experts.
set -euo pipefail
repo=/Users/diego/code/lwie
work=${WORK:?a tree of the joined engine}
out=${OUT:-$HOME/lwie-serving-results}
model=${MODEL:-/Users/diego/code/splash/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}
draft=${DRAFT:-$repo/.build/qwen4-drafts-evidence/incoai}
texts=${TEXTS:-$HOME/lwie-speculation-results/sequences.txt}
port=${PORT:-18093}
count=${COUNT:-1024}
bin=$work/target/release
engine=$work/modules/apple-m5-pro/qwen4/compute
mkdir -p "$out/profiles"
# The SDK refuses a model with two matching profiles, so the folder holds this one alone.
export LWIE_PROFILE_DIR=$out/profiles LWIE_MODULE_PATH=$bin/liblwie_module_qwen4.dylib LWIE_HOME=$out/home
install -d -m 700 "$LWIE_HOME"
idle() { if pgrep -xl 'splash|lwied|speculate|ids|repeat'; then echo 'Another engine runs'; exit 1; fi; }

program() {
    "$engine/target/release/examples/speculate" "$model" "$draft" "$out/prompts.txt" "$count" --seed 7 --arms "${ARM:-1x4+3r}" \
        --stops 248044,248046 > "$out/program-$1.jsonl" 2> "$out/program-$1.log"
}
sdk() { "$bin/examples/ids" "$model" "$out/prompts.txt" "$count" 7 "$out/off.json" > "$out/sdk-$1.jsonl" 2> "$out/sdk-$1.log"; }
http() {
    "$bin/lwie" -m "$model" --set "draft=$draft" --set expert-uses=off > "$out/http-$1.log" 2>&1 &
    local client=$!
    until curl -fs "http://127.0.0.1:$port/v1/models" 2> /dev/null | grep -q qwen4; do
        if ! kill -0 $client 2> /dev/null; then cat "$out/http-$1.log"; exit 1; fi
        sleep 1
    done
    ps -o time=,etime= -p "$(pgrep -x lwied)" | sed 's/^/before the replies: /' | tee -a "$out/http-$1.log"
    if "$bin/lwie" status | grep 'Slower expert step'; then "$bin/lwie" stop; exit 1; fi
    python3 "$work/benchmarks/tools/routes.py" http "$out/prompts.txt" "$count" 7 --base "http://127.0.0.1:$port" > "$out/http-$1.jsonl"
    # The processor time of the service for the four replies, and over a minute without requests.
    ps -o time=,etime= -p "$(pgrep -x lwied)" | sed 's/^/after the replies: /' | tee -a "$out/http-$1.log"
    if [ "$1" = 1 ]; then sleep 60; ps -o time=,etime= -p "$(pgrep -x lwied)" | sed 's/^/a minute later: /' | tee -a "$out/http-$1.log"; fi
    footprint "$(pgrep -x lwied)" 2> /dev/null | grep -i 'footprint' | head -3 | tee -a "$out/http-$1.log" || true
    "$bin/lwie" status >> "$out/http-$1.log"
    "$bin/lwie" stop
    wait $client || true
    while pgrep -x lwied > /dev/null; do sleep 1; done
}

case "${1:?see the top of this file}" in
build)
    cd "$work"
    cargo build --release --locked -p lwied -p lwie-cli -p lwie-module-qwen4
    cargo build --release --locked -p lwie --example ids --example repeat
    cargo test --release --locked -p lwie-module-qwen4 --test tokenizer --no-run
    (cd "$engine" && cargo build --release --locked --example speculate)
    install -m 644 profiles/qwen4-35b-a3b.json "$LWIE_PROFILE_DIR/"
    echo "{\"listen\":\"127.0.0.1:$port\",\"embeddings\":{\"enabled\":false}}" > "$LWIE_HOME/config.json"
    printf '{"draft":"%s","expert_uses":"off"}\n' "$draft" > "$out/off.json"
    printf '{"draft":"%s"}\n' "$draft" > "$out/uses.json"
    # The prompts of the four texts have 49, 38, 42 and 43 tokens.
    awk 'BEGIN { split("49 38 42 43", most) } { for (i = 1; i <= most[NR]; i++) printf "%s%s", $i, i < most[NR] ? " " : "\n" }' "$texts" > "$out/prompts.txt"
    awk '{ print "prompt " NR ": " NF " tokens" }' "$out/prompts.txt"
    git log -1 --format=%H | tee "$out/commit"
    ls "$model" "$draft" ;;
tokenizer)
    cd "$work"
    LWIE_QWEN4_MODEL=$model cargo test --release --locked -p lwie-module-qwen4 --test tokenizer -- --ignored --nocapture model_file 2>&1 | tee "$out/tokenizer.log" ;;
routes)
    round=${2:?number}
    idle; sysctl vm.swapusage
    if [ $((round % 2)) = 1 ]; then order='program sdk http'; else order='http sdk program'; fi
    for route in $order; do echo "$route $round"; "$route" "$round"; done
    sysctl vm.swapusage ;;
compare)
    for route in program sdk http; do cat "$out/$route"-[0-9]*.jsonl > "$out/$route.jsonl"; done
    python3 "$work/benchmarks/tools/routes.py" compare "$out"/{program,sdk,http}.jsonl | tee "$out/compare.txt" ;;
repeat)
    idle
    "$bin/examples/repeat" "$model" 256 "$out/uses.json" > "$out/repeat.jsonl" 2> "$out/repeat.log" && echo 'Every seed repeats' || { cat "$out/repeat.log"; exit 1; } ;;
*) echo "No step $1"; exit 1 ;;
esac
