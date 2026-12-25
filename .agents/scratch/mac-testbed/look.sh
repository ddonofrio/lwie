#!/bin/bash
# Read only, about a minute: the energy mode, the sensors at rest, and the raw records of the levels run.
#   OUT=NEW-FOLDER bash look.sh
set -uo pipefail
out=${OUT:?}; here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$out"
clang -O2 -o "$out/smc" "$here/smc.c" -framework IOKit -framework CoreFoundation
swiftc -O -o "$out/burn" "$here/burn.swift"
{ date -u; sysctl hw.model machdep.cpu.brand_string; sw_vers; pmset -g custom; pmset -g therm; uptime; ps -axo %cpu,comm -r | head -6; pgrep -l powermetrics; } > "$out/state.txt" 2>&1
"$out/smc" read > "$out/sensors.txt"
"$out/burn" 1 try mix > "$out/burn-try.tsv"
tar -czf "$out/levels-raw.tgz" -C "$HOME" lwie-levels/watch.jsonl lwie-levels/watch.jsonl.powermetrics.txt lwie-levels/visits.jsonl lwie-levels/processes.jsonl lwie-levels/levels.txt
ls -la "$out"; cat "$out/state.txt"; grep -E '^(F|P)' "$out/sensors.txt"; grep -c '^T' "$out/sensors.txt"; head -4 "$out/burn-try.tsv"
