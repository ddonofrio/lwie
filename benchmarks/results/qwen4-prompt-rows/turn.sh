#!/bin/bash
# New prompts and their experts, under benchmarks/steady.md.
# In modules/apple-m5-pro/qwen4/compute of a clean worktree. Needs MODEL, LONG and OUT (new folder).
# turn.sh tests | cold | lead | experts | warm | sizes | choice | deep | answer-tests | answer | prime | inside-tests | inside | guess-tests | guess | guess-long | guess-reply | guess-range
set -uo pipefail
: "${MODEL:?}" "${LONG:?}" "${OUT:?}"
mkdir -p "$OUT"
export PYTHONPATH=$(git rev-parse --show-toplevel)/benchmarks
S=target/release/examples/plain_step
# A refused process runs once more, under another label. Both stay.
run() {
    local label=$1; shift
    for label in "$label" "$label-again"; do
        python3 -m tools.steady run "$OUT" "$label" -- /usr/bin/time -l "$@" > "$OUT/$label.tsv" 2> "$OUT/$label.err" && return
        echo "$label not accepted"
    done
}
turned() { echo "$1" | tr , '\n' | tail -r | paste -sd , -; }
# Every arm has visits in mirrored order after one that is left out.
times() {
    local label=$1 arms=$2 n order; shift 2
    for n in 1 2 3 4; do
        if ((n % 2)); then order=$arms; else order=$(turned "$arms"); fi
        run "$label-$n" $S "$MODEL" prompt "$LONG" --visits 2 --arms "$order" "$@"
    done
}
guess_texts() {
    : "${ROUTES:?}"
    guessed() { run "$1" $S "$MODEL" prompt "$OUT/$2.txt" --visits 3 --after 4096 --keep 2048 --arms "$3" --tokens "$4" "${@:5}"; }
    part() { awk -v from="$2" -v count="$3" 'NR == 1 { for (i = from; i < from + count; i++) printf "%s ", $i; print "" }' "$1"; }
    prose=$ROUTES/long/prose-1/sequences.txt
    { part "$LONG" 1 6000; part "$prose" 101 4100; } > "$OUT/code-after-prose.txt"
    { part "$LONG" 1 6000; part "$LONG" 20001 4100; } > "$OUT/code-after-code.txt"
    { part "$prose" 101 6000; part "$LONG" 1 4100; } > "$OUT/prose-after-code.txt"
    { part "$prose" 101 6000; part "$ROUTES/long/prose-2/sequences.txt" 90 4100; } > "$OUT/prose-after-prose.txt"
    # The store has nearly all that the prompt needs.
    { part "$LONG" 1 6000; { part "$LONG" 1 2048; part "$LONG" 1 2048; } | tr -d '\n'; echo; } > "$OUT/code-again.txt"
}
sysctl vm.swapusage >> "$OUT/swap.txt"
case ${1:?} in
tests)
    cargo test --release --locked --lib --test prompt --test prefix --test ngram --test expert_slots --test prompt_experts --test choice --test speculation_device --test draft_run -- --nocapture \
        2>&1 | tee "$OUT/tests.log" | grep -E '^test |^error'
    cargo build --release --locked --example plain_step --example prompt_attention_time ;;
cold) times cold rows-late,best,lead-3 --cold-rows --tokens 1000,4000 ;;
lead) times lead best,lead-8,lead-10 --cold-rows --tokens 4000 ;;
# The forms of QWEN4-90, the default since then, against the ones before.
experts) times experts "best,best-one_sum@pair-hold32-step32-once-bf16" --tokens "${TOKENS:-64,1000,4000}" ;;
warm) times warm rows-late,best --tokens 1000,4000 ;;
# The choice of blocks of QWEN4-75: sizes of its kernels with made inputs, and whole prompts.
sizes) python3 -m tools.steady run "$OUT" sizes -- target/release/examples/prompt_attention_time 2 0.5 4,11,12,13,14,15,16 32000 100000 > "$OUT/sizes.csv" ;;
choice) times choice best-sifted_blocks,best --tokens 4000,8000,32000 ;;
# The last token inside the pass, of QWEN4-97, against a step for it. "next" has the token after it.
answer-tests)
    { cargo test --release --locked --test prompt an_answer -- --nocapture
      cargo test --release --locked --test prefix --test speculation_device -- --nocapture; } 2>&1 | tee "$OUT/answer-tests.log" | grep -E '^test |^error'
    cargo build --release --locked --example plain_step ;;
answer)
    times answer last-step,best --tokens 64,256,1000,4000
    times turn last-step,best --tokens 4024 --turn 24 ;;
# The experts of the last tokens in the store, of QWEN4-99. Four texts from places of the long one, each a visit.
prime)
    awk '{ for (from = 1; from + 4200 <= NF; from += int(NF / 4)) { for (i = 0; i < 4200; i++) printf "%s ", $(from + i); print "" } }' "$LONG" > "$OUT/texts.txt"
    primed() {
        local label=$1 n order; shift
        for n in $(seq "$1"); do
            if ((n % 2)); then order=$ARMS; else order=$(turned "$ARMS"); fi
            run "$label-$n" $S "$MODEL" prime "$OUT/texts.txt" --visits 1 --steps 64 --prime "$order" "${@:2}"
        done
    }
    ARMS=${ARMS:-last-step,0,1,16,64}
    primed prime-4000 4 --from 4000
    primed prime-1000 2 --from 1000
    primed prime-turn 2 --from 4024 --turn 24 ;;
# A pass that works in slots of the store, of QWEN4-100, against one with fresh memory.
inside-tests)
    { cargo test --release --locked --lib --test expert_slots --test prompt --test prefix --test speculation_device -- --nocapture; } 2>&1 \
        | tee "$OUT/inside-tests.log" | grep -E '^test |^error'
    cargo build --release --locked --example plain_step ;;
inside)
    times inside fresh,best --tokens 64,256,1000,4000
    times inside-turn fresh,best --tokens 4024 --turn 24
    times inside-long fresh,best --tokens 32000 ;;
# Likely experts read before the routes of their block are known, of QWEN4-101. ROUTES has the
# folder with the texts of issue 48. The store holds code or prose when a prompt of either comes.
guess-tests)
    { cargo test --release --locked --lib prompt -- --nocapture
      cargo test --release --locked --test prompt --test prefix -- --nocapture; } 2>&1 | tee "$OUT/guess-tests.log" | grep -E '^test |^error'
    cargo build --release --locked --example plain_step ;;
guess)
    guess_texts
    guessed code-again-1 code-again guess-0,best 2,24,64,256
    guessed code-after-code-1 code-after-code guess-0,best 24,64,256
    guessed code-after-prose-1 code-after-prose guess-0,best 24,64,128,256,448
    guessed prose-after-code-1 prose-after-code best,guess-0 24,64,256
    run turn-1 $S "$MODEL" prompt "$OUT/code-after-code.txt" --visits 5 --arms guess-0,best --tokens 4024 --turn 24
    guessed code-again-2 code-again best,guess-0 2,24,64,256
    guessed prose-after-prose-1 prose-after-prose guess-0,best 24,64,256 ;;
# Guesses in place of reading every expert ahead, with the n-gram rows of a new text.
guess-long)
    guess_texts
    arms=${ARMS:-best,guess-long,guess-long-probe}
    for file in code-after-prose prose-after-code code-after-code prose-after-prose; do
        guessed "long-$file" $file "$arms" "${TOKENS:-300,400,500,520,600,700}" --cold-rows
    done ;;
# The default since QWEN4-102 against everything ahead from 512 tokens on.
guess-range)
    guess_texts
    for file in ${FILES:-code-after-prose prose-after-code code-after-code prose-after-prose}; do
        guessed "range-$file" $file "${ARMS:-ahead-512,best}" "${TOKENS:-450,638,680,760,850,940}" --cold-rows
    done ;;
# A turn after a prompt of 4,000 tokens and 256 steps over the text of a reply. The turn goes on in code or changes to prose.
guess-reply)
    guess_texts
    guessed prose-after-prose prose-after-prose guess-0,best 24,64,256
    { part "$LONG" 20001 4256; part "$prose" 101 200; } | tr -d '\n' > "$OUT/reply-prose.txt"; echo >> "$OUT/reply-prose.txt"
    part "$LONG" 20001 4500 > "$OUT/reply-code.txt"
    for kind in code prose; do
        run "reply-$kind" $S "$MODEL" prompt "$OUT/reply-$kind.txt" --visits 4 --arms guess-0,best --tokens 4320 --turn 64 --reply 256
    done ;;
# Two processes, 40 s a prompt.
deep)
    run deep-1 $S "$MODEL" prompt "$LONG" --visits 1 --arms stages-sifted_blocks,stages --tokens 99000
    run deep-2 $S "$MODEL" prompt "$LONG" --visits 1 --arms best,best-sifted_blocks --tokens 99000 ;;
esac
sysctl vm.swapusage >> "$OUT/swap.txt"
