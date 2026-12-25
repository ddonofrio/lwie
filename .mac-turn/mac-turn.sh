#!/bin/bash
# The turns of the joined engine on the Mac. Usage: mac-turn.sh PART MODEL SEQUENCES [DRAFT]
# Run in modules/apple-m5-pro/qwen4/compute of a tree at the commit in heads.txt. Parts, in order:
#   test | score | rows | copies | ngram
# OUT (a results folder), and for `score` FIDELITY (benchmarks/fidelity.py), REFERENCE (run-4),
# OWN (Splash's own report) and PYTHON come from the environment. `copies` needs EDIT, the token
# IDs of issue-122/edit-request.json, which prompt_ids.rs there prints.
set -uo pipefail
part=$1 model=$2 texts=$3 draft=${4:-}
: "${OUT:?}"; mkdir -p "$OUT"
run() { cargo run --release --locked --quiet --example "$@"; }
case $part in
test)
    # A failure ends the turn: hand the Mac on, and tell the owner of the piece and the coordinator.
    cargo test --release --locked --no-fail-fast -- --nocapture --test-threads=1 > "$OUT/test.log" 2>&1; status=$?
    # The review of PR 110 waits for the lines of the draft's run.
    sed -n '/Running tests\/draft_run.rs/,/^test result/p' "$OUT/test.log" > "$OUT/draft-run.log"
    grep -E "^test result|FAILED|panicked" "$OUT/test.log"; exit $status ;;
score)
    : "${FIDELITY:?}" "${REFERENCE:?}" "${OWN:?}" "${PYTHON:?}"
    for rows in 1 2 4 8; do
        [ "$(df -g "$OUT" | awk 'NR==2{print $4}')" -ge 12 ] || { echo "Less than 12 GiB free"; exit 1; }
        run plain_step -- "$model" score "$texts" "$OUT/joined-$rows" --prompts 49,38,42,43 --rows $rows > "$OUT/joined-$rows.txt" 2> "$OUT/joined-$rows.err" || exit 1
        "$PYTHON" "$FIDELITY" compare "$REFERENCE" "$OUT/joined-$rows" --own "$OWN" > "$OUT/joined-$rows.json"; echo "$rows rows: exit $? of the comparison"
        if [ "$rows" != 1 ]; then
            # How often the first choices agree with those of passes of one row.
            "$PYTHON" "$FIDELITY" compare "$REFERENCE" "$OUT/joined-$rows" --base "$OUT/joined-1" > "$OUT/joined-$rows-against-1.json"; echo "$rows rows against 1: exit $?"
            rm -r "${OUT:?}/joined-$rows"
        fi
    done
    rm -r "${OUT:?}/joined-1" ;;
rows)
    run verify_pass -- "$model" rows "$texts" > "$OUT/rows.tsv" 2> "$OUT/rows.err" || exit 1
    python3 "$(dirname "$0")/costs.py" "$OUT/rows.tsv" src/speculation/pace.rs ;;
copies)
    : "${draft:?}" "${EDIT:?}"
    run speculate -- "$model" "$draft" "$texts" 512 --prompts 49,38,42,43 --arms 1x4,1x4+3,1x4r --visits 2 > "$OUT/copies-ordinary.jsonl" 2> "$OUT/copies-ordinary.err" || exit 1
    run speculate -- "$model" "$draft" "$EDIT" 1200 --stops 248044,248046 --arms 1x4,1x4+3,1x4+6a --visits 4 > "$OUT/copies-edit.jsonl" 2> "$OUT/copies-edit.err" ;;
ngram)
    # TEXTS holds the folders of the four texts, whose prompts have 49, 38, 42 and 43 tokens.
    : "${TEXTS:?}"; read -r a b c d <<< "$TEXTS"
    run ngram_times -- "$model" texts "$a" 49 "$b" 38 "$c" 42 "$d" 43 > "$OUT/ngram-texts.txt" 2>&1
    run ngram_times -- "$model" reads > "$OUT/ngram-reads.txt" 2>&1 ;;
*) echo "Unknown part $part"; exit 1 ;;
esac
