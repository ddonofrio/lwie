#!/bin/bash
# Runs every device test of the newer joined tree. Usage: test-next.sh BUNDLE COMMIT
# Run it in the worktree ~/lwie-joined, which has to be clean. Results go to ~/lwie-joined-results/COMMIT.
set -uo pipefail
bundle=$1 commit=$2 out=$HOME/lwie-joined-results/$2 failed=0
mkdir -p "$out"
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "The worktree has changes"; exit 1; }
p=claude/project-thread
git fetch --quiet origin main $p-5ou85r $p-b4sbxa $p-nr4jd7 $p-e285zk $p-70h42t $p-dmeve3 $p-dijrju $p-agzyov $p-hmp6bq $p-fqlphz $p-ncf72y && git fetch --quiet "$bundle" joined-next joined-next-whole || exit 1
git switch --quiet --detach "$commit" || exit 1
echo "At $(git rev-parse --short=8 HEAD), $(date -u +%H:%M) UTC"
sysctl vm.swapusage; pmset -g therm | tail -3
run() {
    local name=$1 crate=$2 began; shift 2; began=$(date +%s)
    (cd "modules/apple-m5-pro/qwen4/$crate" && cargo test --release --locked --no-fail-fast "$@") > "$out/$name.log" 2>&1
    local status=$?
    [ $status = 0 ] || failed=1
    echo "== $name: exit $status, $(($(date +%s) - began)) s, $(grep -E '^test result' "$out/$name.log" | awk '{p+=$4; f+=$6} END {print p+0 " passed, " f+0 " failed"}')"
    grep -E "FAILED|panicked|^error" "$out/$name.log" | head -20
}
run compute compute -- --nocapture --test-threads=1
run long compute --test long -- --ignored --nocapture --test-threads=1
run plugin plugin -- --nocapture --test-threads=1
sysctl vm.swapusage
[ $failed = 0 ] && echo "ALL PASS" || echo "SOMETHING FAILED"
exit $failed
