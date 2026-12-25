#!/bin/bash
# Runs the device tests of PR 125 and then of the newer joined tree. Usage: test-both.sh BUNDLE...
# Run it in the worktree ~/lwie-joined, which has to be clean. Results go to ~/lwie-joined-results/next.
set -uo pipefail
bundles=("$@") out=$HOME/lwie-joined-results/next
mkdir -p "$out"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "The worktree has changes"; exit 1; }
git fetch --quiet origin main claude/project-thread-ncf72y || exit 1
for bundle in "${bundles[@]}"; do git fetch --quiet "$bundle" joined-next || exit 1; done
sysctl vm.swapusage; pmset -g therm | tail -3
for tree in "pr125 87fca25d" "joined 128a75dc"; do
    read -r name commit <<< "$tree"
    git switch --quiet --detach "$commit" || exit 1
    for crate in compute plugin; do
        began=$(date +%s)
        (cd "modules/apple-m5-pro/qwen4/$crate" && cargo test --release --locked --no-fail-fast -- --nocapture --test-threads=1) > "$out/$name-$crate.log" 2>&1
        echo "== $name $crate at $(git rev-parse --short HEAD): exit $?, $(($(date +%s) - began)) s"
        grep -cE "^test result: ok" "$out/$name-$crate.log"
        grep -E "FAILED|panicked|^error" "$out/$name-$crate.log" | head -20
    done
done
sysctl vm.swapusage
