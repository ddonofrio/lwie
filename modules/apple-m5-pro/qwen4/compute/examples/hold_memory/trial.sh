#!/bin/sh
# Runs the arms of QWEN4-30 on an idle Mac, with Splash and lwied stopped. The
# slots fill the plan that main had on 24 December 2026, with 100 MB for the process.
#
#     trial.sh MODEL-00001-of-00002.gguf RESULTS arms
#     trial.sh MODEL-00001-of-00002.gguf RESULTS hold NAME [options of hold_memory]
#
# Every run writes one file to RESULTS: the fill, the hold, and which programs
# have compressed or swapped memory before, during and after it.
set -eu
model=$1 results=$2 command=$3
shift 3
cd "$(dirname "$0")/../.."
tool=target/release/examples/hold_memory
mkdir -p "$results"

programs() {
    echo "# programs $1"
    sysctl vm.swapusage kern.memorystatus_vm_pressure_level
    top -l 1 -o cmprs -n 12 -stats pid,command,mem,cmprs | tail -n 13
}

run() {
    name=$1
    shift
    log="$results/$name.txt"
    [ ! -e "$log" ] || { echo "$log exists"; exit 1; }
    { echo "# $name: $*"; programs before; } > "$log"
    "$tool" "$model" "$@" >> "$log" 2>&1 &
    held=$!
    while kill -0 $held 2>/dev/null && ! grep -q '^second' "$log"; do sleep 0.2; done
    programs during > "$log.during"
    wait $held && result=held || result=failed
    { cat "$log.during"; programs after; echo "# result $result"; } >> "$log"
    rm "$log.during"
    echo "$name $result: $(grep '^Error' "$log" || true)"
    sleep 30
}

# 9,349 slots fill the plan. 9,114, and 8,265 beside a full context, have the bytes
# of the store of 9,016 slots that failed before.
arm() {
    round=$1 name=$2
    set -- --seconds 10 --forget 1
    case $name in
        plain-warm)   set -- "$@" --engine 0 --slots 9349 --warm 7000 ;;
        pages-warm)   set -- "$@" --engine 0 --slots 9349 --warm 7000 --pages 1 ;;
        step-warm)    set -- "$@" --engine 0 --slots 9349 --warm 7000 --step 1 ;;
        engine-warm)  set -- "$@" --slots 9349 --warm 7000 ;;
        plain-cold)   set -- "$@" --engine 0 --slots 9349 ;;
        engine-cold)  set -- "$@" --slots 9349 ;;
        empty-warm)   set -- "$@" --engine 0 --slots 9114 --warm 7000 ;;
        context-warm) set -- "$@" --engine 0 --slots 8265 --warm 7000 --context 131072 ;;
    esac
    run "$round-$name" "$@"
}

case $command in
    arms)
        for name in plain-warm engine-warm pages-warm step-warm plain-cold engine-cold empty-warm context-warm; do
            arm 1 $name
        done
        for name in context-warm empty-warm engine-cold plain-cold step-warm pages-warm engine-warm plain-warm; do
            arm 2 $name
        done ;;
    hold)
        run "$@" ;;
esac
