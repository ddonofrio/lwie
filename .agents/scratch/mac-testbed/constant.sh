#!/bin/bash
# The GPU's clock, power, temperature and fan under a constant load, in three states of the Mac. About 25 minutes.
#   OUT=NEW-FOLDER [STATES="usual fan low"] bash constant.sh
# usual = as the Mac is. fan = the fan held at its factory maximum. low = Low Power Mode.
# It puts the energy mode and the fan back as they were, also when it is stopped.
set -uo pipefail
out=${OUT:?}; here=$(cd "$(dirname "$0")" && pwd); states=${STATES:-usual fan low}
[ ! -e "$out" ] || { echo "$out exists"; exit 1; }
mkdir -p "$out"
clang -O2 -o "$out/smc" "$here/smc.c" -framework IOKit -framework CoreFoundation && cp "$out/smc" "$out/smcfan" && swiftc -O -o "$out/burn" "$here/burn.swift" || exit 1
sudo -n true || { echo "no sudo without a password"; exit 1; }
before=$(pmset -g custom | awk '$1=="powermode" {print $2; exit}')
echo "energy mode before: ${before:-not shown}" | tee "$out/log.txt"
pids=()
child() { sudo -n kill -TERM $(pgrep -P "$1") 2>/dev/null; }
fan=
finish() {
    trap - EXIT INT TERM
    [ -n "$fan" ] && child "$fan"
    sleep 2; sudo -n "$out/smc" fan-auto | tee -a "$out/log.txt"
    [ -n "$before" ] && sudo -n pmset -a powermode "$before"
    child "$power"; kill "$watch" 2>/dev/null
    { echo "at the end:"; pmset -g custom; "$out/smc" read | grep '^F'; pgrep -l 'powermetrics|smcfan'; } | tee -a "$out/log.txt"
}
trap finish EXIT; trap 'exit 1' INT TERM
sudo -n powermetrics --samplers gpu_power,cpu_power,thermal -i 1000 > "$out/powermetrics.txt" 2>&1 & power=$!
"$out/smc" watch "$out/sensors.tsv" & watch=$!
say() { echo "$(date +%s) $*" | tee -a "$out/log.txt"; }
burn() { say "burn $*"; "$out/burn" "$1" "$2" mix >> "$out/burn.tsv"; }
for state in $states; do
    say "state $state"
    case $state in
        fan) sudo -n "$out/smcfan" fan-max 900 >> "$out/fan.txt" 2>&1 & fan=$! ;;
        low) [ -n "$before" ] || { say "no energy mode to go back to, low left out"; continue; }; sudo -n pmset -a powermode 1 ;;
    esac
    sleep 120
    burn 150 "$state-cold"
    if [ $state = low ]; then rests=15; else rests="15 45 90"; fi
    for rest in $rests; do sleep "$rest"; burn 45 "$state-after-$rest"; done
    if [ $state = fan ]; then child "$fan"; fan=; sleep 2; cat "$out/fan.txt" | tail -2; fi
    if [ $state = low ]; then sudo -n pmset -a powermode "$before"; fi
done
finish
