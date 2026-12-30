#!/bin/bash
# The short fidelity and memory measurements before the beta series, on the Mac mini:
#   measure.sh STAGE...     or measure.sh all, for every stage in this order
#   build      the programs of both modules, once
#   tests      the device tests of the prompt's forms, `router_rounded` among them
#   sizes      #88: first choices of passes of 1 and 8 rows, arms none, f32 and all
#   router     #240: whole prompts with `router_rounded`. Writes OUT/router.verdict: gain or none
#   mid        #214: `state_joined` after 8,000 tokens, and #191: `four_lists`, `state_rounded` and both there. With a gain in `router`, also `router_rounded` there
#   near       #191: `four_lists`, `state_rounded` and both after 4,000 tokens
#   long       #191: the same after 32,000 tokens, and the usual texts. With a gain in `router`, #240 too
#   verdicts   the rule of qwen4-long-context/README.md over the batches
#   rests      #159: the process part of the memory plan, and a store after 660 s of rest
#   rounding   #239: the FP16 rounding of a Qwen3.5 prompt by its length. It goes last
# `all` passes over a stage that ended: remove OUT/STAGE.done to run it again. A stage that stopped goes on
# where it was, as far as its script can. OUT/stop ends `all` after a stage.
# It holds the lock of the Mac, so it refuses to start beside another measurement or build.
#   LONG_RESULTS  the results of the longer run of 32,000 tokens, with its env.sh: MODEL, E,
#                 LONG, PYTHON, SPLASH_BIN, SPLASH_LIB, MODEL_ROOT
#   DRAFT         folder of the Qwen4 draft
#   GGUF, IDS     OmniCoder-9B Q8_0, and a JSON array of 50,000 token IDs or more, for `rounding`
#   OUT           folder for the results, outside of the repository
set -euo pipefail
[ $# -gt 0 ] || { awk 'NR > 1 { if (!sub(/^# ?/, "")) exit; print }' "$0"; exit 2; }
if [ "${LWIE_MEASURE_LOCKED:-}" != yes ]; then
    export LWIE_MEASURE_LOCKED=yes
    lock=/private/tmp/lwie-native-$(id -u).lock
    exec lockf -kt 0 "$lock" /usr/bin/caffeinate -i "$0" "$@"
fi
root=$(cd "$(dirname "$0")/../../.." && pwd)
results=$root/benchmarks/results
own_out=${OUT:-$HOME/lwie-beta-measure}
before=${LONG_RESULTS:-$HOME/lwie-long-results}
draft=${DRAFT:-$HOME/code/lwie/.build/qwen4-drafts-evidence/incoai}
if [ -e "$before/env.sh" ]; then
    # shellcheck disable=SC1091
    set -a; . "$before/env.sh"; set +a
fi
# env.sh names the folder of the longer run, and this run has its own.
export OUT=$own_out FIRST=$before BASE=best PYTHONPATH=$root/benchmarks PYTHONDONTWRITEBYTECODE=1
: "${MODEL:?}" "${E:?}" "${LONG:?}" "${PYTHON:?}"
q4=$root/modules/apple-m5-pro/qwen4/compute
q35=$root/modules/apple-m5-pro/qwen3.5/compute
fp16=(--no-default-features --features "prefill-fp16,attention-matrix,recurrent-gates-fused,kv-shared")
long=$results/qwen4-long-context/run.sh
mkdir -p "$OUT"
cd "$q4"  # Where run.sh and stages.sh look for the programs

room() { # GIB  A fidelity batch fills the disk with dumps
    df -k "$OUT" | tail -1 | awk -v need="$1" '{printf "%.1f GiB free, %d needed\n", $4 / 1048576, need; exit $4 < need * 1048576}' ||
        { echo "Free some disk, then start the same command again"; exit 4; }
}
gains() { [ "$(cat "$OUT/router.verdict" 2> /dev/null)" = gain ]; }
batch() { # NAME ARMS...
    local name=$1; shift
    [ ! -e "$OUT/scores-$name/whole" ] || return 0
    room 14
    [ "${name%-*}" = more ] || [ -e "$OUT/scores-$name/splash.json" ] || "$long" splash "$name"
    FORMS="$*" "$long" forms "$name"
}
passed() { # LOG  A filter that finds no test reports success
    grep -q '^test result: ok\. [1-9]' "$1" || { echo "$1: no test ran, or one failed"; exit 1; }
}

stage() {
case $1 in
build)
    cargo build --release --locked --example plain_step --example speculate
    cargo test --release --locked --lib --test prompt --no-run
    (cd "$q35" && cargo test --release --locked --lib "${fp16[@]}" --no-run) ;;
tests)
    cargo test --release --locked --lib engine::device::prompt -- --nocapture --test-threads=1 2>&1 | tee "$OUT/tests-kernels.txt"
    passed "$OUT/tests-kernels.txt"
    cargo test --release --locked --test prompt every_form_of_the_kernels_gives_the_same_rows -- --nocapture --test-threads=1 2>&1 | tee "$OUT/tests-forms.txt"
    passed "$OUT/tests-forms.txt" ;;
sizes)
    room 5
    ARMS="none f32 all" OUT=$OUT/sizes "$results/qwen4-verify-pass/stages.sh" ;;
router)
    # Four accepted processes, in mirrored order. `again` is `best` once more, the noise of equal arms.
    for n in 1 2 3 4; do
        [ ! -e "$OUT/router-$n.accepted" ] || continue
        arms=best,again,best+router_rounded
        ((n % 2)) || arms=best+router_rounded,again,best
        for try in 1 2 3; do
            label=router-$n-$try
            if "$PYTHON" -m tools.steady run "$OUT/steady" "$label" -- /usr/bin/time -l target/release/examples/plain_step "$MODEL" \
                prompt "$LONG" --tokens 4000,32000 --arms "$arms" --visits 2 > "$OUT/$label.tsv" 2> "$OUT/$label.err"; then
                echo "$label.tsv" > "$OUT/router-$n.accepted"
                break
            fi
            echo "$label: refused"
        done
        [ -e "$OUT/router-$n.accepted" ] || { echo "Three processes were refused"; exit 1; }
    done
    "$PYTHON" "$results/beta-series/router.py" "$OUT" | tee "$OUT/router.txt" ;;
mid)
    [ -e "$OUT/texts/mid-3/sequences.txt" ] || { rm -rf "$OUT"/texts/mid-*; "$long" mid-texts; }
    arms="unjoined neither four state state_four"; ! gains || arms="$arms router three"
    for name in mid-1 mid-2 mid-3; do
        # shellcheck disable=SC2086
        batch "$name" $arms
    done ;;
near)
    [ -e "$OUT/texts/near-3/sequences.txt" ] || { rm -rf "$OUT"/texts/near-*; "$long" near-texts; }
    arms="neither four state state_four"; ! gains || arms="$arms three"
    for name in near-1 near-2 near-3; do
        # shellcheck disable=SC2086
        batch "$name" $arms
    done ;;
long)
    # `state_rounded` may run in short prompts too, and the 32,000 tokens were scored with the forms of 25 December only.
    usual="neither state"; arms="neither four state state_four"
    ! gains || { usual="$usual router"; arms="$arms router three"; }
    FORMS=$usual "$long" forms-usual | tee "$OUT/usual.txt"
    for name in more-1 more-2 more-3; do
        # shellcheck disable=SC2086
        batch "$name" $arms
    done ;;
verdicts)
    "$long" pair state_joined unjoined neither mid-1 mid-2 mid-3
    for length in mid near more; do
        for form in four state state_four; do "$long" pair "$form" neither "$form" "$length-1" "$length-2" "$length-3"; done
    done
    if gains; then
        "$long" pair router_rounded neither router mid-1 mid-2 mid-3
        "$long" pair router_rounded neither router more-1 more-2 more-3
        for length in mid near more; do "$long" pair three neither three "$length-1" "$length-2" "$length-3"; done
    fi
    cat "$OUT/usual.txt" "$OUT"/usual-*.json ;;
rests)
    [ -d "$draft" ] || { echo "No draft in $draft"; exit 1; }
    pgrep -xl 'splash|lwied|teacher-logits' && { echo 'Something else is running'; exit 1; }
    # The reading after the replies needs a first prompt of 30,000 tokens or more.
    "$PYTHON" -c 'import sys; print(*open(sys.argv[1]).readline().split()[:32000])' "$LONG" > "$OUT/rests-prompt.txt"
    sysctl vm.swapusage | tee "$OUT/rests-swap.txt"
    # The requests that keep the memory resident end 600 s after the last command, so the rest passes that.
    /usr/bin/time -l target/release/examples/speculate "$MODEL" "$draft" "$OUT/rests-prompt.txt" 256 \
        --stream-embedding --stream-draft --rests 660 > "$OUT/rests.tsv" 2> "$OUT/rests.err"
    sysctl vm.swapusage | tee -a "$OUT/rests-swap.txt"
    grep -e '^# process' -e '^steps' "$OUT/rests.tsv" ;;
rounding)
    : "${GGUF:?}" "${IDS:?}"
    # The rule in PREFILL-07 reads 50,000 IDs. Their serial prompt goes token by token.
    (cd "$q35" && LWIE_TEST_GGUF=$GGUF LWIE_TEST_LONG_IDS=$IDS LWIE_TEST_LENGTHS=${LENGTHS:-2900,10000,50000} \
        cargo test --release --locked --lib "${fp16[@]}" fp16_prompt_rounding_by_position_and_length \
        -- --ignored --nocapture --test-threads=1 2>&1) | tee "$OUT/rounding.txt"
    passed "$OUT/rounding.txt" ;;
*) echo "No stage $1"; exit 2 ;;
esac
}

[ "$1" != all ] || { whole=yes; set -- build tests sizes router mid near long verdicts rests rounding; }
for current; do
    [ ! -e "$OUT/stop" ] || { echo "Stopped before $current: $OUT/stop exists"; exit 0; }
    [ -z "${whole:-}" ] || [ ! -e "$OUT/$current.done" ] || { echo "== $current was done"; continue; }
    echo "== $current $(date '+%H:%M:%S')"
    { echo "$current"; date -u; git -C "$root" rev-parse HEAD; git -C "$root" status --porcelain --untracked-files=no; } >> "$OUT/stages.log"
    stage "$current"
    touch "$OUT/$current.done"
    echo "== $current ended $(date '+%H:%M:%S')"
done
