#!/bin/bash
# The forms that were off or untimed before the beta series, under benchmarks/steady.md.
# From the root of a clean worktree: run.sh STEP. OUT is a new folder outside of it.
#   build      both modules, once
#   rows       #63: the joint attention reader. Needs GGUF
#   readers    #63: the bits and the time of a plain step against a pass, with each reader. Needs GGUF
#   near       #63: the same and the passes beside the threshold of the matrix reader. Needs GGUF
#   accepted   #294: a count without times. Needs GGUF, HEAD and INPUTS (JSON arrays of IDs, by commas)
#   replies    #63: replies by each reader, their tokens beside the stored ones of llama.cpp.
#              Needs GGUF, HEAD and READER_INPUTS (files of IDs, by spaces, each beside its -ref.json)
#   requests   #294: whole requests with each vocabulary, the head fed with none, all or the last positions.
#   requests-longer  #294: the forms that gain there on some texts, in replies of 4,096 tokens and in sampled ones
#              Needs GGUF, HEAD and REQUEST_INPUTS (files of IDs or texts, by spaces)
#   shared-head #264: shared prompt blocks with the head loaded. Needs GGUF, HEAD, IDS_10 and IDS_50
#   shapes     #295: kernel shapes at 2 and 4 rows. Needs GGUF
#   shared     #264: shared prompt blocks. Needs GGUF, IDS_10 and IDS_50 (JSON arrays of IDs)
#   narrow     #264: blocks of 1,024. Needs the same as shared
#   trial      #295: the three shapes that win at 2 rows, and those with the three under 1%, in whole passes, four processes. Needs GGUF
#   joined     #194, ends #227, rounded #191: prompts of Qwen4. Need MODEL and LONG (a line of IDs)
#   drafts     #294: the time of a draft with each vocabulary. Needs GGUF and HEAD
#   pairs      #191: STATE_PAIRS at 32 to 1,024 tokens. Needs MODEL and LONG
#   chained    #84: chained experts also in blocks that miss one, at 5 to 8 rows. Needs MODEL, LONG and SEQUENCES (three lines)
#   lists      #191: FOUR_LISTS against today at 2,500 to 8,000 tokens. Needs MODEL and LONG
#   lists-far  #191: the same at 2,100 to 32,000 tokens, to find where it stops gaining
#   probes     #227: the probe, other sizes of it and guesses, by the rows of the last group. Needs MODEL and LONG
#   own-block  #144: the worth of the model's own block at temperature 0, on the processor. Needs MODEL, PYTHON and
#              BLOCK_DATA, the folder of issue 121 with its records and the forms of 25 December
#   primed     #91: a reply after a prompt, a cold store. Needs MODEL, LONG and SHORT (prose, then code)
#   primed-more #91: the same from a store that holds the experts, and larger counts. Needs MODEL, LONG and SHORT
#   primed-replies #91: the same in the loop that serves replies. Needs MODEL, DRAFT, LONG and SHORT
#   heads      #162: the grids by heads at 8 rows. Needs MODEL and OLD_HEADS
#   passes     #162: the sizes of the passes of replies, a count. Needs MODEL, DRAFT and SEQUENCES (prompts)
#   guesses    #107: experts read ahead. Needs MODEL, DRAFT and AHEAD, a worktree at 57f4362a with speculate built
#   ported     #107: the same on today's engine. Needs MODEL, DRAFT, USES (a file of saved uses) and AHEAD, a worktree
#              at eab6ce4c
#   ported-long #107: the same in replies of 1,024 tokens. Needs the same, after `ported`
#   together   #63: two requests in one pass against each alone, by the matrix reader. Needs GGUF and HEAD
#   splash-04  #63: the requests of SPLASH-04 through the SDK, with the matrix reader and without it. Needs GGUF, HEAD, TREE and COMMIT
#   reader-fidelity #311: the matrix reader and the split one against llama.cpp on real text. Needs GGUF, PYTHON, LLAMA
#              (its source at 7b923e60) and LLAMA_LIB (its libraries)
#   joint-readers #311: joint prose replies by reader and by commit. Needs what `merge-63` left in BATTERY, and BENCHPY
#   packed     #63: the split reader with packed weights. Needs GGUF, TREE and PACKED, its commit
#   joint-fidelity, more-fidelity  #311: the same for eight and for two requests at once; for a conversation and after 125,000 tokens. The second needs
#              CONVERSATION_REPLY, the 1,024 tokens of its stored reply
#   gate       PR 306: ./scripts/check and the device tests at GATE. Needs TREE
#   ahead-tests, ahead-start  #107: read ahead only at the start of a reply, at START, over three replies. Needs AHEAD and what `ported` left
#   priced     #327: ordinary requests with a head by main, by the reader alone and by the price that follows it. Needs TOOLS, BENCHPY, BATTERY
#   ahead-longer  #107: eight more pairs of replies of 4,096 tokens
#   ahead-control  #107: the control twice beside two forms of `ahead-start`, and replies of 4,096 tokens
#   second-gate, shared-context, ahead-late  #329, #264 and #107 at the commit SECOND of the second pull request
#   late-test, late-times  #294: the head fed during the reply, at the commit LATE of the second pull request
#   packed-more #63: the same against equal arms, in longer runs. Needs the same
#   merge-63   #63: what pull request 306 needs before its merge. Needs GGUF, HEAD, TREE (a worktree to move), COMMIT,
#              TOOLS (a tree with the protocol of the Qwen3.5 series), BENCHPY (its Python) and BATTERY, a new folder
#   recurrent  #267: needs MODEL, SEQUENCES (three lines) and OLD, a worktree at bcbafbfa with verify_pass built
set -uo pipefail
: "${1:?}" "${OUT:?}"
ROOT=$(git rev-parse --show-toplevel)
export PYTHONPATH=$ROOT/benchmarks LWIE_TEST_GGUF=${GGUF:-} LWIE_MTP_GGUF=${HEAD:-}
Q35=$ROOT/modules/apple-m5-pro/qwen3.5/compute Q4=$ROOT/modules/apple-m5-pro/qwen4/compute
S=$Q4/target/release/examples/plain_step
BEST=pair-hold32-step32-once-bf16-advance
mkdir -p "$OUT"
# A refused process runs once more, under another label. Both stay.
run() {
    local label=$1; shift
    for label in "$label" "$label-again"; do
        python3 -m tools.steady run "$OUT" "$label" -- /usr/bin/time -l "$@" > "$OUT/$label.txt" 2> "$OUT/$label.err" && {
            # The testbed judges the machine and not the program.
            grep -q '^test result: FAILED' "$OUT/$label.txt" || return 0
            echo "$label: the test failed"; exit 1
        }
        echo "$label: not accepted"
    done
}
# The steps on fidelity: `fidelity NAME TEXT ENDS CONTEXTS` scores windows of a text in $out, JOINT=1 as requests of one session.
fidelity_setup() {
    out=$OUT/$1 here=$ROOT/benchmarks/results/beta-forms; mkdir -p "$out"; rm -f "$out"/*.jsonl "$out"/*.log
    c++ -std=c++17 -O2 -Wall -I"${LLAMA:?}/include" -I"$LLAMA/ggml/include" "$here/teacher.cpp" -L"${LLAMA_LIB:?}" -Wl,-rpath,"$LLAMA_LIB" -lllama -o "$out/teacher" || exit 1
    git ls-files 'modules/**/*.rs' | xargs cat 2>/dev/null | head -c 800000 > "$out/code.txt"
    git ls-files '.agents/investigations/*.md' | xargs cat 2>/dev/null | head -c 800000 > "$out/prose.txt"
    cat > "$out/next.sh" <<SH
#!/bin/bash
set -e
"$out/teacher" "$GGUF" "\$1/ids.json" "\$3" "\$1/llama.f32" 2> "$out/teacher.err"
"$PYTHON" -B "$here/reader_fidelity.py" score "\$1" "\$2" "\$3" "\$LWIE_FIDELITY_NAME" "$out/scores.jsonl"
rm -f "\$1"/*.f32
SH
    chmod +x "$out/next.sh"
}
fidelity() {
    LWIE_FIDELITY_NAME=$1 LWIE_FIDELITY_TEXT=$out/$2 LWIE_FIDELITY_ENDS=$3 LWIE_FIDELITY_CONTEXTS=$4 LWIE_FIDELITY_JOINT=${JOINT:-0} \
        LWIE_FIDELITY_STEPS=${STEPS:-1024} LWIE_FIDELITY_OUT=$out LWIE_FIDELITY_NEXT=$out/next.sh \
        lib reader_logits_along_text >> "$out/$1.log" 2>&1 || { tail -5 "$out/$1.log"; return 1; }
}
fidelity_report() {
    for part in one joint; do
        grep $([ $part = one ] && echo -v) '"text": "joint' "$out/scores.jsonl" > "$out/scores-$part.jsonl" || continue
        echo "== requests: $part"; "$PYTHON" -B "$here/reader_fidelity.py" report "$out/scores-$part.jsonl"
    done | tee "$out/report.txt"
}
lib() { "$(cat "$OUT/lib")" "$1" --ignored --nocapture --test-threads=1; }
timed() { local label=$1; shift; run "$label" "$(cat "$OUT/lib")" "$1" --ignored --nocapture --test-threads=1; }
turned() { echo "$1" | tr , '\n' | tail -r | paste -sd , -; }
prompts() {
    local label=$1 arms=$2 n order; shift 2
    for n in 1 2 3 4; do
        if ((n % 2)); then order=$arms; else order=$(turned "$arms"); fi
        run "$label-$n" "$S" "$MODEL" prompt "$LONG" --arms "$order" "$@"
    done
}
sysctl vm.swapusage >> "$OUT/swap.txt"
case $1 in
build)
    # `accepted` needs a feature that no timed program has, so it gets a program of its own.
    built() {
        local name=$1; shift
        (cd "$Q35" && cargo test --release --locked --lib "$@" --no-run 2>&1 | tee "$OUT/build-$name.log" | sed -n 's/.*Executable.*(\(.*\))/\1/p' | tail -1 > "$OUT/$name.part"
            read -r path < "$OUT/$name.part"; case $path in /*) ;; *) path=$PWD/$path ;; esac; test -f "$path" && test -x "$path" && echo "$path" > "$OUT/$name")
    }
    built lib && built lib-mtp --features bench-mtp || exit 1
    (cd "$Q4" && cargo build --release --locked --example plain_step --example speculate --example verify_pass) ;;
rows)
    for visit in 1 2; do
        for context in 1000 10000 50000 100000; do
            LWIE_ROWS_CONTEXT=$context timed "rows-$context-$visit" attention_rows_bits_and_pass_times
        done
    done ;;
readers)
    for context in 1000 4000 10000 50000 100000; do LWIE_ROWS_CONTEXT=$context timed "one-reader-$context" one_reader_for_steps_and_passes; done ;;
near)
    LWIE_ROWS_CONTEXT=2048 timed one-reader-2048 one_reader_for_steps_and_passes
    for context in 2048 3000; do LWIE_ROWS_CONTEXT=$context timed "rows-$context-1" attention_rows_bits_and_pass_times; done ;;
ordered)
    # The matrix reader after its weights are summed in one order: bits at both sides of the borders of products and
    # spans, then the times that placed it, once more.
    for context in 1000 2044 2048 3000 4000 4092 8188 10000 50000 100000; do
        LWIE_ROWS_CONTEXT=$context timed "ordered-shapes-$context" matrix_shapes_bits_and_step_times
    done
    for context in 3000 50000 100000; do LWIE_ROWS_CONTEXT=$context timed "ordered-step-$context" one_reader_for_steps_and_passes; done
    for context in 3000 10000 100000; do LWIE_ROWS_CONTEXT=$context timed "ordered-rows-$context" attention_rows_bits_and_pass_times; done
    for name in conversation-10000-lane1-d code-50000-lane1 code-100000-lane1; do
        LWIE_MTP_INPUTS=${I:-/private/var/tmp/lwie-v5/inputs/individual}/$name.json run "ordered-replies-$name" "$(cat "$OUT/lib-mtp")" replies_by_attention_reader --ignored --nocapture --test-threads=1
    done ;;
together)
    # Two requests in one pass by the matrix reader against each alone by the same reader: bits of states and logits,
    # then whole replies with the draft head and with copied text.
    python3 - "${I:-/private/var/tmp/lwie-v5/inputs/individual}" "$OUT/dumps" <<'PY' || exit 1
import json, os, sys
source, folder = sys.argv[1:]
os.makedirs(folder, exist_ok=True)
for name in ("code-10000-lane1", "code-10000-lane2", "prose-10000-lane1", "conversation-10000-lane1"):
    kind = "-d" if name[:4] != "code" else ""
    prompt = json.load(open(f"{source}/{name}{kind}.json"))
    reply = json.load(open(f"{source}/{name}-ref.json")).get("ids") or [0]  # some have only their bytes
    json.dump({"prompt_ids": prompt, "output_ids": reply}, open(f"{folder}/{name}.json", "w"))
prompt = json.load(open(f"{source}/prose-10000-lane1-d.json"))[:3000]
json.dump({"prompt_ids": prompt, "output_ids": [0]}, open(f"{folder}/prose-3000.json", "w"))
PY
    export LWIE_SEQ_READER=always LWIE_TEST_DUMPS=$OUT/dumps LWIE_TEST_LONG_DUMP=$OUT/dumps/prose-3000.json
    export LWIE_SEQ_PAIRS=code-10000-lane1+code-10000-lane2,prose-10000-lane1+conversation-10000-lane1
    for test in ${TESTS:-sequences_lane_pass_leaves sequences_speculative_lanes_roll_back sequences_speculative_joint_returns}; do
        run "together-$test" "$(cat "$OUT/lib-mtp")" "$test" --ignored --nocapture --test-threads=1
    done ;;
splash-04)
    # One of the three code requests left the plain reply at token 459 in December. Each arm serves every request twice.
    git -C "${TREE:?}" checkout -q --detach "${COMMIT:?}" &&
        (cd "$TREE" && cargo build --release --locked -p lwie --example replay && cargo build --release --locked -p lwie-module-qwen35) || exit 1
    here=$ROOT/benchmarks/results/beta-forms
    for kind in code prose; do
        for arm in drafted-auto plain-auto drafted-off plain-off plain-from; do
            head=${HEAD:?} reader=${arm#*-}
            [ "${arm%-*}" = plain ] && head=off
            # A session without a head keeps its plain steps on the other reader, so this arm names the reader of a head.
            [ $reader = from ] && reader=from:3000
            echo "{\"mtp_head\":\"$head\",\"attention_matrix\":\"$reader\"}" > "$OUT/splash-04-$arm.load.json"
            LWIE_MODULE_PATH=$TREE/target/release/liblwie_module_qwen35.dylib run "splash-04-$kind-$arm" \
                "$TREE/target/release/examples/replay" "$GGUF" "$here/splash-04-$kind.json" "$OUT/splash-04-$arm.load.json"
        done
    done
    python3 "$here/splash_04.py" "$OUT" | tee "$OUT/splash-04-replies.txt" ;;
packed)
    # The split reader with its weights side by side: the kernel alone, then bits and times in the engine, two processes a length.
    git -C "${TREE:?}" checkout -q --detach "${PACKED:?}" && cd "$TREE/modules/apple-m5-pro/qwen3.5/compute" || exit 1
    swift tests/attention_chunked_metal.swift src > "$OUT/packed-kernel.txt" 2>&1 || { tail -5 "$OUT/packed-kernel.txt"; exit 1; }
    tail -1 "$OUT/packed-kernel.txt"
    program=$(cargo test --release --locked --lib --no-run 2>&1 | tee "$OUT/packed-build.log" | sed -n 's/.*Executable.*(\(.*\))/\1/p' | tail -1)
    [ -x "$program" ] || { tail -5 "$OUT/packed-build.log"; exit 1; }
    for visit in 1 2; do
        for context in 1000 10000 50000 100000; do
            LWIE_ROWS_CONTEXT=$context run "packed-$context-$visit" "$program" packed_weights_bits_and_pass_times --ignored --nocapture --test-threads=1
        done
    done ;;
reader-fidelity)
    # The matrix reader and the split one against llama.cpp along real text: eight windows, each after four prompt lengths, and then
    # the four of prose after 10,000 tokens as requests of one session. No times.
    fidelity_setup reader-fidelity
    for text in code prose; do fidelity $text $text.txt 102000,117000,132000,147000 3000,10000,50000,100000 || exit 1; done
    JOINT=1 fidelity joint prose.txt 102000,117000,132000,147000 10000 || exit 1
    fidelity_report ;;
joint-fidelity)
    # The same for eight requests of 10,000 tokens and for two of 50,000, prose. Eight score 512 positions at a time, for the disk.
    fidelity_setup joint-fidelity
    for back in 0 512; do
        ends=; for end in 13000 30000 47000 64000 81000 98000 115000 132000; do ends=$ends,$((end - back)); done
        JOINT=1 STEPS=512 fidelity joint-8 prose.txt "${ends#,}" 10000 || exit 1
    done
    for ends in 102000,132000 117000,147000; do JOINT=1 fidelity joint-2 prose.txt $ends 50000 || exit 1; done
    fidelity_report ;;
more-fidelity)
    # One request: a stored conversation of 10,000 tokens with the reply it got, and four windows after 125,000 tokens.
    fidelity_setup more-fidelity
    "$PYTHON" - "${CONVERSATION_REPLY:?}" /private/var/tmp/lwie-v5/inputs/individual/conversation-10000-lane1-d.json "$out/conversation.json" <<'PY' || exit 1
import json, sys
reply, prompt = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
prompt = prompt["ids"] if isinstance(prompt, dict) else prompt
assert (len(prompt), len(reply)) == (10000, 1024), (len(prompt), len(reply))
json.dump(prompt + reply, open(sys.argv[3], "w"))
PY
    fidelity conversation conversation.json 11024 3000,10000 || exit 1
    for text in code prose; do fidelity $text $text.txt 132000,147000 125000 || exit 1; done
    fidelity_report ;;
packed-more)
    # `packed` gave 0.03 to 0.23% on plain steps from 10,000 tokens on, about the spread of equal arms. Each reader runs twice here,
    # in four turned orders and 24 visits, so that the two equal arms show what is noise.
    git -C "${TREE:?}" checkout -q --detach "${PACKED:?}" && git -C "$TREE" apply "$ROOT/benchmarks/results/beta-forms/packed-more.patch" || exit 1
    program=$(cd "$TREE/modules/apple-m5-pro/qwen3.5/compute" && cargo test --release --locked --lib --no-run 2>&1 | tee "$OUT/packed-more-build.log" | sed -n 's/.*Executable.*(\(.*\))/\1/p' | tail -1)
    program=${program/#target/$TREE/modules/apple-m5-pro/qwen3.5/compute/target}
    git -C "$TREE" checkout -q -- .
    [ -x "$program" ] || { tail -5 "$OUT/packed-more-build.log"; exit 1; }
    for visit in 1 2; do
        for context in 10000 50000 100000; do
            LWIE_ROWS_VISITS=24 LWIE_ROWS_CONTEXT=$context run "packed-more-$context-$visit" "$program" packed_weights_bits_and_pass_times --ignored --nocapture --test-threads=1
        done
    done ;;
joint-readers)
    "${BENCHPY:?}" -B "$ROOT/benchmarks/results/beta-forms/joint_readers.py" "${BATTERY:?}" /private/var/tmp/lwie-v5 "$OUT/joint-readers" | tee "$OUT/joint-readers.txt"
    exit "${PIPESTATUS[0]}" ;;
gate)
    # What pull request 306 needs before it merges: the whole ./scripts/check and the device tests at its last commit. No times.
    git -C "${TREE:?}" checkout -q --detach "${GATE:?}" && [ -z "$(git -C "$TREE" status --porcelain)" ] || exit 1
    log=$OUT/gate-tests.txt failed=0; git -C "$TREE" log -1 --format='commit %H' > "$log"
    tests() { echo "== $*" >> "$log"; "$@" >> "$log" 2>&1 || { failed=1; echo "FAILED: $*" | tee -a "$log"; }; }
    device() {
        local before; before=$(wc -l < "$log")
        tests cargo test --release --locked --lib --features bench-mtp --manifest-path "$C35" "$1" -- --ignored --nocapture --test-threads=1
        # A filter that finds no test reports success.
        tail -n "+$((before + 1))" "$log" | grep '^test result: ok. [1-9]' > /dev/null || { failed=1; echo "NO TEST PASSED: $1" | tee -a "$log"; }
    }
    C35=$TREE/modules/apple-m5-pro/qwen3.5/compute/Cargo.toml C4=$TREE/modules/apple-m5-pro/qwen4/compute/Cargo.toml
    (unset LWIE_TEST_GGUF; "$TREE/scripts/check") > "$OUT/gate-check.txt" 2>&1; code=$?
    echo "CHECK ends with $code" | tee -a "$log"; [ $code = 0 ] || failed=1
    tests cargo test --release --locked --manifest-path "$C4" --test recurrent the_short_code_keeps_every_bit
    tests cargo test --release --locked --manifest-path "$C4" -- --include-ignored --test-threads=1
    export LWIE_SEQ_READER=always LWIE_TEST_DUMPS=$OUT/dumps LWIE_TEST_LONG_DUMP=$OUT/dumps/prose-3000.json
    export LWIE_SEQ_PAIRS=code-10000-lane1+code-10000-lane2,prose-10000-lane1+conversation-10000-lane1
    for test in hidden_state_ every_column_of_every_projection packed_weights_bits sequences_lane_pass_leaves sequences_speculative_lanes_roll_back \
        sequences_speculative_joint_returns d02_seeded plain_pairs_reuse production_pair_uses pair_defaults_follow; do device $test; done
    LWIE_ROWS_CONTEXT=4092 device matrix_shapes_bits_and_step_times
    grep -E '^(commit|== |CHECK|FAILED|NO TEST|test result)' "$log" | grep -v ' 0 passed; 0 failed'
    exit $failed ;;
gate-lanes)
    # Two checks of `gate` failed. Without LWIE_SEQ_READER, which only this branch reads, a session of two reads long caches with
    # another reader in passes than in steps. So: main as it is, and GATE with one reader for both.
    log=$OUT/gate-lanes.txt; : > "$log"
    for arm in "origin/main default" "${GATE:?} default" "$GATE always" "$GATE off"; do
        set -- $arm
        git -C "${TREE:?}" checkout -q --detach "$1" || exit 1
        [ $2 = default ] || sed -i '' 's|^    model.set_matrix_products(false).unwrap();|&\n    model.set_matrix_reader("'$2'".parse().unwrap()).unwrap();|' "$TREE/modules/apple-m5-pro/qwen3.5/compute/src/sequences_check.rs"
        echo "ARM $1 $2, changed: $(git -C "$TREE" diff --numstat | cut -f1-2 | tr '\t\n' '+ ')" >> "$log"
        for test in sequences_lane_pass_leaves sequences_speculative_lanes_roll_back; do
            LWIE_TEST_DUMPS=$OUT/dumps LWIE_TEST_LONG_DUMP=$OUT/dumps/prose-3000.json cargo test --release --locked --lib --features bench-mtp \
                --manifest-path "$TREE/modules/apple-m5-pro/qwen3.5/compute/Cargo.toml" $test -- --ignored --nocapture --test-threads=1 >> "$log" 2>&1
        done
        git -C "$TREE" checkout -q -- .
    done
    grep -E '^(ARM|SEQ_|test result|error)' "$log" ;;
priced)
    # Main, then the matrix reader with the old price of a draft (what `merge-63` built), then the price that follows the reader.
    proto=${TOOLS:?}/benchmarks/results/omnicoder-m5-pro-v5/protocol; works=()
    for one in main=95430c05 reader=f37d4aa3 after=1f47895f; do
        work=/private/var/tmp/lwie-priced-${one%=*}; [ ${one%=*} = reader ] && work=${BATTERY:?}
        [ -e "$work/builds.json" ] || "${BENCHPY:?}" -B "$proto/battery.py" "$work" build --revision "${one#*=}" --model "$GGUF" --head "$HEAD" || exit 1
        works+=("${one%=*}=$work")
    done
    "$BENCHPY" -B "$ROOT/benchmarks/results/beta-forms/priced.py" "$proto" run "${works[@]}"; code=$?
    "$BENCHPY" -B "$ROOT/benchmarks/results/beta-forms/priced.py" "$proto" compare "${works[@]}" | tee "$OUT/priced.txt"
    exit $code ;;
merge-63)
    # Every stored reply of the series with the reader of pull request 306, and sampled pairs. CHECKS=1 adds the device tests.
    git -C "${TREE:?}" checkout -q --detach "${COMMIT:?}" || exit 1
    if [ -n "${CHECKS:-}" ]; then
    log=$OUT/merge-63-tests.txt; : > "$log"
    tests() { echo "== $*" >> "$log"; "$@" >> "$log" 2>&1 || echo "FAILED: $*" | tee -a "$log"; }
    C35=$TREE/modules/apple-m5-pro/qwen3.5/compute/Cargo.toml C4=$TREE/modules/apple-m5-pro/qwen4/compute/Cargo.toml
    tests cargo test --release --locked --workspace --manifest-path "$TREE/Cargo.toml"
    tests cargo test --release --locked --manifest-path "$C35"
    tests cargo test --release --locked --manifest-path "$C4"
    for test in sequences_lane_pass_leaves sequences_speculative_lanes_roll_back matrix_shapes_bits d02_seeded hidden_state_ \
        plain_pairs_reuse production_pair_uses pair_defaults_follow; do
        LWIE_ROWS_CONTEXT=4092 tests cargo test --release --locked --lib --features bench-mtp --manifest-path "$C35" "$test" -- --ignored --nocapture --test-threads=1
    done
    grep -E '^(== |FAILED|test result)' "$log"
    fi
    for seed in 1 2; do
        for name in conversation-10000-lane1-d code-10000-lane2; do
            LWIE_MTP_SEED=$seed LWIE_MTP_INPUTS=${I:-/private/var/tmp/lwie-v5/inputs/individual}/$name.json run "sampled-$name-$seed" \
                "$(cat "$OUT/lib-mtp")" replies_by_attention_reader --ignored --nocapture --test-threads=1
        done
    done
    proto=${TOOLS:?}/benchmarks/results/omnicoder-m5-pro-v5/protocol
    [ -e "${BATTERY:?}/builds.json" ] || "${BENCHPY:?}" -B "$proto/battery.py" "$BATTERY" build --revision "$COMMIT" --model "$GGUF" --head "$HEAD" || exit 1
    "$BENCHPY" -B "$ROOT/benchmarks/results/beta-forms/stored_replies.py" "$proto" "$BATTERY" run; code=$?
    "$BENCHPY" -B "$ROOT/benchmarks/results/beta-forms/stored_replies.py" "$proto" "$BATTERY" compare /private/var/tmp/lwie-v5 | tee "$OUT/merge-63-replies.txt"
    exit $code ;;
replies)
    for input in ${READER_INPUTS:?}; do
        LWIE_MTP_INPUTS=$input run "replies-$(basename "$input" .json)" "$(cat "$OUT/lib-mtp")" replies_by_attention_reader --ignored --nocapture --test-threads=1
    done ;;
accepted)
    LWIE_MTP_INPUTS=${INPUTS:?} "$(cat "$OUT/lib-mtp")" accepted_drafts_by_prompt_mode_and_vocabulary --ignored --nocapture --test-threads=1 > "$OUT/accepted.txt" 2>&1
    # A filter that finds no test reports success.
    grep -q '^test result: ok. 1 passed' "$OUT/accepted.txt" ;;
requests)
    # The product's draft loop, three texts a kind. The head sees none, all or the last positions of the prompt.
    c=context:16384
    for input in ${REQUEST_INPUTS:?}; do
        LWIE_TEST_ARMS=empty@$c,again@$c,feed@$c,last512@$c,last1024@$c,last2048@$c,last4096@$c,last8192@$c,empty@context:24576,empty@context:32768,empty@high,empty@exact,last2048@high \
            LWIE_MTP_INPUTS=$input run "requests-$(basename "${input%.*}")" "$(cat "$OUT/lib-mtp")" request_times_by_prompt_mode_and_vocabulary --ignored --nocapture --test-threads=1
    done ;;
requests-longer)
    # The two forms of `requests` that gain on some texts: replies of 4,096 tokens, then sampled ones of 1,024.
    c=context:16384; export LWIE_TEST_ARMS=empty@$c,again@$c,feed@$c,empty@context:24576
    for form in long sampled; do
        for input in ${REQUEST_INPUTS:?}; do
            case $input in *code*lane[23]*) continue ;; esac
            if [ $form = long ]; then set -- LWIE_MTP_TOKENS=4096; else set -- LWIE_MTP_SAMPLED=1; fi
            export "$1"; LWIE_MTP_INPUTS=$input run "requests-$form-$(basename "${input%.*}")" "$(cat "$OUT/lib-mtp")" request_times_by_prompt_mode_and_vocabulary --ignored --nocapture --test-threads=1
            unset "${1%%=*}"
        done
    done ;;
shared-head)
    # Today's count with a head is 3 at 10,000 tokens and 4 at 50,000. A process for each count gives its peak memory in the .err file.
    export LWIE_TEST_HEAD=1 LWIE_TEST_FIXTURES=0
    for length in 10 50; do
        ids=IDS_$length; export LWIE_TEST_LONG_IDS=${!ids:?}
        LWIE_TEST_OUTPUTS=0 LWIE_TEST_ARMS=shared3,shared4,shared6,shared8 LWIE_TEST_ROUNDS=$((length == 10 ? 4 : 2)) \
            timed "shared-head-$length" shared_prompt_blocks_report_outputs_and_prompt_time
        for blocks in 3 4 6 8; do
            LWIE_TEST_OUTPUTS=32 LWIE_TEST_ARMS=shared$blocks timed "shared-head-$length-peak-$blocks" shared_prompt_blocks_report_outputs_and_prompt_time
        done
    done ;;
shapes)
    for n in 1 2 3 4; do
        LWIE_SPEC_NS=2,4 LWIE_SPEC_ROUNDS=9 LWIE_SPEC_SWEEP=${SWEEP:-1:0:4,1:1:4,2:0:4,2:1:4,4:0:4,4:1:4,1:0:8,2:0:8,2:1:8,4:1:8,1:0:8:2,2:0:8:2,4:1:8:2} \
            timed "shapes-$n" measure_multi_position_projections_in_place
    done ;;
shared)
    # The bits first, without times.
    LWIE_TEST_FIXTURES=0 LWIE_TEST_LONG_IDS=${IDS_10:?} LWIE_TEST_ARMS=shared0,shared6,shared8 LWIE_TEST_OUTPUTS=32 \
        lib shared_prompt_blocks_report_outputs_and_prompt_time > "$OUT/shared-bits.txt" 2>&1
    # A session without a head takes four blocks today, so shared0 is the control.
    for length in 10 50; do
        ids=IDS_$length
        LWIE_TEST_FIXTURES=0 LWIE_TEST_OUTPUTS=0 LWIE_TEST_ARMS=shared0,shared6,shared8 LWIE_TEST_ROUNDS=$((length == 10 ? 4 : 2)) LWIE_TEST_LONG_IDS=${!ids:?} \
            timed "shared-$length" shared_prompt_blocks_report_outputs_and_prompt_time
    done ;;
narrow)
    # Blocks of 1,024 with the kernels of a full block. A context just above the prompt keeps the bits of the whole one.
    LWIE_TEST_FIXTURES=0 LWIE_TEST_LONG_IDS=$IDS_10,$IDS_50 LWIE_TEST_ARMS=shared0,shared8,narrow16 LWIE_TEST_OUTPUTS=8 \
        lib shared_prompt_blocks_report_outputs_and_prompt_time > "$OUT/narrow-bits.txt" 2>&1
    for length in 10 50; do
        ids=IDS_$length
        LWIE_TEST_FIXTURES=0 LWIE_TEST_OUTPUTS=0 LWIE_TEST_ARMS=shared8,narrow8,narrow16 LWIE_TEST_ROUNDS=$((length == 10 ? 4 : 2)) LWIE_TEST_LONG_IDS=${!ids:?} \
            timed "narrow-$length" shared_prompt_blocks_report_outputs_and_prompt_time
    done ;;
trial)
    for n in 1 2 3 4; do LWIE_ROWS_CONTEXT=${CONTEXT:-10000} timed "trial-all-$n" trial_shapes_in_whole_passes; done ;;
joined) prompts joined "best,best@$BEST,best@$BEST-joined" --tokens 32,64,128,256 --visits 6 ;;
ends) prompts ends best,probe-0 --tokens 49602 --visits 2 ;;
probes)
    # Two full groups, then 16, 64, 150 and 449 rows.
    prompts probes best,again,probe-0,probe-1,probe-4,guess-long,guess-long-probe --tokens 16401,16449,16535,16834 --visits 2 ;;
own-block)
    # The four replies of issue 121 and the three of its repeats, in one folder, so that each form is fitted on all of them.
    out=$OUT/own-block tool=$ROOT/benchmarks/results/beta-forms/own_block.py data=${BLOCK_DATA:?}
    rm -rf "$out"; mkdir -p "$out/records" "$out/costs" "$out/forms"
    tar xzf "$data/records.tgz" -C "$out/records"
    (cd "$Q4" && cargo build --release --locked --example second_opinion --example replay) &&
        "$PYTHON" "$tool" join "$out/texts" "$out/lattice" "$out/record" \
            "$out/records/texts" "$data/lattice-incoai-g" "$data/repeats/greedy/texts" "$data/repeats/greedy/lattice" &&
        "$PYTHON" "$ROOT/benchmarks/replay_record.py" "$out/texts" "$out/record" --draft incoai="$out/lattice" &&
        "$Q4/target/release/examples/second_opinion" "$MODEL" "$out/texts" "$out/lattice" "$ROOT/benchmarks/replay/forms-block.json" "$out/forms" > "$out/forms.log" 2>&1 &&
        "$PYTHON" "$ROOT/benchmarks/second_opinion.py" "$out/record" "$out/forms" --write "$out/scored" > "$out/points.txt" &&
        "$PYTHON" "$tool" weights "$data/forms/scored/l" "$out/scored" &&
        "$PYTHON" "$tool" costs "$ROOT/benchmarks/replay/costs-paired.json" "$out/costs" || exit 1
    for form in "$out"/scored/*/; do
        for length in short 32k 97k; do
            "$Q4/target/release/examples/replay" "$form" "$out/costs/costs-$length.json" "$form/arms-loop.json" 128 > "$form/$length.jsonl" || exit 1
        done
    done
    "$PYTHON" "$tool" report "$out/scored" > "$OUT/own-block.txt" ;;
rounded)
    prompts rounded best,best+state_rounded --tokens 4000,32000 --visits 2
    prompts rounded-long best,best+state_rounded --tokens 99000 --visits 1 ;;
drafts)
    for n in 1 2; do
        LWIE_MTP_VOCAB=context:16384,context:24576,high,exact run "drafts-$n" "$(cat "$OUT/lib-mtp")" measure_draft_cost --ignored --nocapture --test-threads=1
        LWIE_MTP_VOCAB=context:16384,context:32768 run "drafts-wide-$n" "$(cat "$OUT/lib-mtp")" measure_draft_cost --ignored --nocapture --test-threads=1
    done ;;
pairs)
    # A short prompt waits for the SSD, which hides the device. A store that holds its experts shows it.
    prompts pairs-warm best,again,best+state_pairs --tokens 32,64,128,256,512,1024 --visits 6 --warm --keep 1024
    prompts pairs best,again,best+state_pairs --tokens 32,64,128,256,512,1024 --visits 6 ;;
chained)
    for line in 0 1 2; do
        run "chained-$line" "$Q4/target/release/examples/verify_pass" "$MODEL" chained "${SEQUENCES:?}" --line $line --rows 5,6,7,8 --between "${LONG:?}"
    done ;;
lists) prompts lists best,again,best+four_lists --tokens 2500,4000,8000 --visits 3 ;;
lists-far) prompts lists-far best,again,best+four_lists --tokens 2100,3000,12000,16000,24000,32000 --visits 2 ;;
primed)
    # Each arm needs a process of its own, whose store is cold. SHORT has a line of prose, then one of code.
    n=0
    for arm in 0 16 64 64 16 0 0 64 16 16 64 0; do
        n=$((n + 1))
        run "primed-short-$n-$arm" "$S" "$MODEL" prime "${SHORT:?}" --cold --from 800 --steps 256 --prime "$arm"
        run "primed-other-$n-$arm" "$S" "$MODEL" prime "$SHORT" --cold --other --from 800 --steps 256 --prime "$arm"
    done
    n=0
    for arm in 0 64 64 0 64 0 0 64; do
        n=$((n + 1))
        run "primed-$n-$arm" "$S" "$MODEL" prime "$LONG" --cold --from "${FROM:-99000}" --steps 256 --prime "$arm"
    done ;;
primed-replies)
    # The loop that serves replies, at temperature 0 so that every arm writes the same text. A process has a cold store:
    # its first reply follows prose, and the second one code after a reply of another kind.
    n=0
    for arm in 0 64 256 256 64 0 64 0 256 256 0 64; do
        n=$((n + 1))
        run "primed-replies-$n-$arm" "$Q4/target/release/examples/speculate" "$MODEL" "${DRAFT:?}" "$SHORT" 512 --prompts 800,800 --temperature 0 --seed 1 --prime "$arm"
    done
    n=0
    for arm in 0 64 64 0 64 0 0 64; do
        n=$((n + 1))
        run "primed-replies-long-$n-$arm" "$Q4/target/release/examples/speculate" "$MODEL" "$DRAFT" "$LONG" 512 --prompts "${FROM:-99000}" --temperature 0 --seed 1 --prime "$arm"
    done ;;
primed-more)
    # The cost where the store holds the experts of both texts, and larger counts from a cold one.
    for n in 1 2 3 4; do
        if ((n % 2)); then order=0,16,64,256; else order=256,64,16,0; fi
        run "primed-warm-$n" "$S" "$MODEL" prime "$SHORT" --from 800 --steps 256 --visits 4 --prime "$order"
    done
    n=0
    for arm in 64 256 1024 1024 256 64 64 256 1024 1024 256 64; do
        n=$((n + 1))
        run "primed-more-short-$n-$arm" "$S" "$MODEL" prime "$SHORT" --cold --from 800 --steps 256 --prime "$arm"
        run "primed-more-other-$n-$arm" "$S" "$MODEL" prime "$SHORT" --cold --other --from 800 --steps 256 --prime "$arm"
    done
    n=0
    for arm in 64 256 256 64 256 64 64 256; do
        n=$((n + 1))
        run "primed-more-$n-$arm" "$S" "$MODEL" prime "$LONG" --cold --from "${FROM:-99000}" --steps 256 --prime "$arm"
    done ;;
heads)
    # #162 at 8 rows: OLD_HEADS is a worktree at 958f0dca with `dense_time` built for 8 rows alone.
    run heads-8 "${OLD_HEADS:?}/modules/apple-m5-pro/qwen4/compute/target/release/examples/dense_time" "$MODEL" heads ;;
guesses)
    # #107 on its own branch: 256 tokens for one prompt, then 256 for one of the other kind, one arm a process.
    # Every arm has the rooms, so their price is in none of the differences.
    n=0
    for order in "off one two" "two one off" "one off two" "two off one"; do
        n=$((n + 1))
        for pair in "$OUT"/pair-*.txt; do
            for arm in $order; do
                case $arm in off) rule= ;; one) rule=+next-block:misses=4 ;; two) rule=+next-block:misses=4:most=2 ;; esac
                run "guesses-$(basename "$pair" .txt)-$n-$arm" "${AHEAD:?}/modules/apple-m5-pro/qwen4/compute/target/release/examples/speculate" \
                    "$MODEL" "${DRAFT:?}" "$pair" 256 --arms "1x4r$rule" --seed $((n * 100)) --ahead 16
            done
        done
    done ;;
ported)
    # The same reader on today's engine. One arm a process, with and without the uses of earlier replies.
    P=${AHEAD:?}/modules/apple-m5-pro/qwen4/compute
    (cd "$P" && cargo test --release --locked --test expert_step --test verify --test expert_ahead &&
        cargo build --release --locked --example speculate) > "$OUT/ported-tests.txt" 2>&1 || { echo "a test failed"; exit 1; }
    [ -e "$OUT/saved.uses" ] || cp "${USES:?}" "$OUT/saved.uses"
    n=0
    for order in "none off one two" "off two none one" "two one off none" "one none two off"; do
        n=$((n + 1))
        for pair in "$OUT"/pair-*.txt; do
            for arm in $order; do
                case $arm in none) rule= rooms=0 ;; off) rule= rooms=16 ;; one) rule=@next-block:misses=4 rooms=16 ;; two) rule=@next-block:misses=4:most=2 rooms=16 ;; esac
                for start in cold saved; do
                    set -- "$MODEL" "${DRAFT:?}" "$pair" 256 --arms "1x4r$rule" --seed $((n * 100))
                    [ $rooms = 0 ] || set -- "$@" --ahead $rooms
                    [ $start = cold ] || set -- "$@" --uses "$OUT/saved.uses"
                    run "ported-$(basename "$pair" .txt)-$n-$arm-$start" "$P/target/release/examples/speculate" "$@"
                done
            done
        done
    done ;;
ahead-tests)
    # The device tests of the form of #107 that ends with the start of a reply, at START.
    git -C "${AHEAD:?}" checkout -q --detach "${START:?}" && cd "$AHEAD/modules/apple-m5-pro/qwen4/compute" || exit 1
    cargo test --release --locked --test expert_step --test verify --test expert_ahead --test expert_slots --test expert_store --test prompt -- --test-threads=1 > "$OUT/ahead-tests.txt" 2>&1; code=$?
    grep -E '^test result|FAILED|panicked|^error' "$OUT/ahead-tests.txt"
    grep -q '^test .*guesses_in_borrowed_slots_change_no_bit.* ok$' "$OUT/ahead-tests.txt" || { echo "the borrowed slots were not tested"; exit 1; }
    exit $code ;;
ahead-start)
    # That form over three replies of 1,024 tokens, the third of the kind of the second: four texts, two turned orders, both stores.
    P=${AHEAD:?}/modules/apple-m5-pro/qwen4/compute
    git -C "$AHEAD" checkout -q --detach "${START:?}" && (cd "$P" && cargo build --release --locked --example speculate) || exit 1
    for pair in prose-code:prosenew-codenew code-prose:codenew-prosenew prosenew-codenew:prose-code codenew-prosenew:code-prose; do
        { cat "$OUT/pair-${pair%:*}.txt"; sed -n 2p "$OUT/pair-${pair#*:}.txt"; } | sed '/^$/d' > "$OUT/three-${pair%:*}.txt"
        [ "$(wc -l < "$OUT/three-${pair%:*}.txt")" -eq 3 ] || exit 1
    done
    n=0 first=
    # The first processes read the model from the disk. AGAIN=1 repeats the arms that they were compared with, after one that does not count.
    [ -n "${AGAIN:-}" ] && first=1 && run ahead-warm-up "$P/target/release/examples/speculate" "$MODEL" "${DRAFT:?}" "$OUT/three-code-prose.txt" 1024 --arms 1x4r
    for order in "none one128 one256 one512 two256" "two256 one512 one256 one128 none"; do
        [ -n "$first" ] && [ $n = 1 ] && break
        n=$((n + 1))
        for three in "$OUT"/three-*.txt; do
            for arm in $order; do
                for start in saved cold; do
                    [ -n "$first" ] && [ "$(basename "$three")-$start" != three-code-prose.txt-saved ] && continue
                    set -- "$MODEL" "${DRAFT:?}" "$three" 1024 --seed $((n * 100))
                    case $arm in none) set -- "$@" --arms 1x4r ;; one*) set -- "$@" --arms "1x4r@next-block:misses=4:first=${arm#one}" ;; two*) set -- "$@" --arms "1x4r@next-block:misses=4:most=2:first=${arm#two}" ;; esac
                    if [ $start = saved ]; then cp "$OUT/saved.uses" "$OUT/ahead-start.uses"; set -- "$@" --uses "$OUT/ahead-start.uses"; fi
                    run "ahead-start-$(basename "$three" .txt)-$n-$arm-$start" "$P/target/release/examples/speculate" "$@"
                done
            done
        done
    done ;;
second-gate)
    # The device tests that the second pull request needs, at SECOND. No times.
    git -C "${TREE:?}" checkout -q --detach "${SECOND:?}" && [ -z "$(git -C "$TREE" status --porcelain)" ] || exit 1
    log=$OUT/second-gate${AGAIN:+-pairs}.txt failed=0; git -C "$TREE" log -1 --format='commit %H' > "$log"
    C35=$TREE/modules/apple-m5-pro/qwen3.5/compute/Cargo.toml C4=$TREE/modules/apple-m5-pro/qwen4/compute/Cargo.toml
    export LWIE_TEST_DUMPS=$OUT/dumps LWIE_TEST_LONG_DUMP=$OUT/dumps/prose-3000.json
    export LWIE_SEQ_PAIRS=code-10000-lane1+code-10000-lane2,prose-10000-lane1+conversation-10000-lane1
    tests() {
        local before; before=$(wc -l < "$log"); echo "== $*" >> "$log"
        "$@" >> "$log" 2>&1 || { failed=1; echo "FAILED: $*" | tee -a "$log"; }
        tail -n "+$((before + 1))" "$log" | grep '^test result: ok. [1-9]' > /dev/null || { failed=1; echo "NO TEST PASSED: $*" | tee -a "$log"; }
    }
    # AGAIN=1 repeats only the two checks that take the pairs above, which the first run did not name.
    if [ -n "${AGAIN:-}" ]; then
        tests cargo test --release --locked --lib --features bench-mtp --manifest-path "$C35" -- --ignored --nocapture --test-threads=1 \
            sequences_speculative_joint_returns sequences_joint_generation
        grep -E '^(commit|SEQ_|test result|FAILED)' "$log"; exit $failed
    fi
    tests cargo test --release --locked --manifest-path "$C4" -- --test-threads=1
    tests cargo test --release --locked --lib --manifest-path "$C35" -- prompt_space prefill::
    tests cargo test --release --locked --lib --manifest-path "$C35" -- --ignored --nocapture --test-threads=1 a_prompt_in_stretches_leaves a_prompt_near_the_end_of_the_context
    tests cargo test --release --locked --lib --features bench-mtp --manifest-path "$C35" -- --ignored --nocapture --test-threads=1 \
        sequences_lane_pass sequences_speculative_ sequences_interleaved sequences_greedy_pair sequences_short_split_pair sequences_joint_generation
    for length in 10 50; do
        ids=IDS_$length
        LWIE_TEST_FIXTURES=0 LWIE_TEST_LONG_IDS=${!ids:?} LWIE_TEST_ARMS=shared0,shared8 LWIE_TEST_OUTPUTS=32 \
            tests cargo test --release --locked --lib --manifest-path "$C35" -- --ignored --nocapture --test-threads=1 shared_prompt_blocks_report_outputs
    done
    grep -E '^(commit|== |FAILED|NO TEST|test result|PREFILL_OUTPUT)|\.\.\. FAILED' "$log" | grep -v ' 0 passed; 0 failed'
    exit $failed ;;
late-test)
    # The head that is fed during the reply, at LATE: its cache, the trunk and the replies against a fed prompt and an unfed one. No times.
    git -C "${TREE:?}" checkout -q --detach "${LATE:?}" && [ -z "$(git -C "$TREE" status --porcelain)" ] || exit 1
    cargo test --release --locked --lib --manifest-path "$TREE/modules/apple-m5-pro/qwen3.5/compute/Cargo.toml" a_late_feed_leaves -- --ignored --nocapture --test-threads=1 > "$OUT/late-test.txt" 2>&1; code=$?
    grep -vE '^ *(Compiling|Finished)|^$' "$OUT/late-test.txt" | tail -20
    grep '^test result: ok. [1-9]' "$OUT/late-test.txt" > /dev/null || exit 1
    exit $code ;;
late-times)
    # Whole requests of that form on the nine texts of `requests`: greedy and sampled, 1,024 and 4,096 tokens.
    git -C "${TREE:?}" checkout -q --detach "${LATE:?}" && [ -z "$(git -C "$TREE" status --porcelain)" ] || exit 1
    late=$(cargo test --release --locked --lib --features bench-mtp --manifest-path "$TREE/modules/apple-m5-pro/qwen3.5/compute/Cargo.toml" --no-run 2>&1 | sed -n 's/.*Executable.*(\(.*\))/\1/p' | tail -1)
    case $late in /*) ;; *) late=$TREE/modules/apple-m5-pro/qwen3.5/compute/$late ;; esac; [ -f "$late" ] || exit 1
    c=context:16384
    late() { local label=$1; shift; run "late-$label" /usr/bin/env "$@" "$late" request_times_by_prompt_mode_and_vocabulary --ignored --nocapture --test-threads=1; }
    for form in "1024 0" "1024 1" "4096 0" "4096 1"; do
        set -- $form; tokens=$1 sampled=$2 arms=empty@$c,late@$c,again@$c
        [ "$form" = "1024 0" ] && arms=$arms,feed@$c
        for input in ${REQUEST_INPUTS:?}; do
            name=$(basename "${input%.*}"); set -- LWIE_MTP_INPUTS=$input LWIE_MTP_TOKENS=$tokens
            # The setting is read as a number, and without it the reply is greedy.
            [ $sampled = 1 ] && set -- "$@" LWIE_MTP_SAMPLED=1
            case $tokens-$name in
                4096-prose-novel|4096-code*)
                    # Both were refused for heat in one process, so each round has its own.
                    late "$tokens-$sampled-$name-r1" "$@" LWIE_TEST_ROUNDS=1 LWIE_TEST_ARMS=empty@$c,late@$c,again@$c
                    late "$tokens-$sampled-$name-r2" "$@" LWIE_TEST_ROUNDS=1 LWIE_TEST_ARMS=again@$c,late@$c,empty@$c ;;
                *) late "$tokens-$sampled-$name" "$@" LWIE_TEST_ROUNDS=2 LWIE_TEST_ARMS=$arms ;;
            esac
        done
    done ;;
shared-context)
    # The head in the default context: the peak memory of each count in a process of its own, then 100,000 tokens.
    export LWIE_TEST_HEAD=1 LWIE_TEST_FIXTURES=0 LWIE_TEST_CONTEXT=102400 LWIE_TEST_OUTPUTS=0
    for one in 10:3 10:4 10:8 50:4 50:8 100:6 100:8; do
        ids=IDS_${one%:*}; export LWIE_TEST_LONG_IDS=${!ids:?}
        LWIE_TEST_ROUNDS=1 LWIE_TEST_ARMS=shared${one#*:} timed "shared-context-${one%:*}-peak-${one#*:}" shared_prompt_blocks_report_outputs_and_prompt_time
    done
    LWIE_TEST_ROUNDS=2 LWIE_TEST_ARMS=shared6,shared8 timed shared-context-100 shared_prompt_blocks_report_outputs_and_prompt_time ;;
ahead-late)
    # The read-ahead of SECOND after prompts of 10,000 and 12,000 tokens, with the control twice.
    P=${AHEAD:?}/modules/apple-m5-pro/qwen4/compute
    git -C "$AHEAD" checkout -q --detach "${SECOND:?}" && (cd "$P" && cargo build --release --locked --example speculate) || exit 1
    { cut -d' ' -f1-10000 "${LONG:?}"; cut -d' ' -f30001-42000 "$LONG"; } > "$OUT/three-long.txt"
    run ahead-warm-up "$P/target/release/examples/speculate" "$MODEL" "${DRAFT:?}" "$OUT/three-long.txt" 64 --arms 1x4r
    for n in 1 2 3 4; do
        if ((n % 2)); then order="none twin256 two256"; else order="two256 twin256 none"; fi
        for arm in $order; do
            for start in saved cold; do
                set -- "$MODEL" "$DRAFT" "$OUT/three-long.txt" 1024 --seed $((n * 100))
                case $arm in two*) set -- "$@" --arms "1x4r@next-block:misses=4:most=2:first=256" ;; *) set -- "$@" --arms 1x4r ;; esac
                if [ $start = saved ]; then cp "$OUT/saved.uses" "$OUT/ahead-start.uses"; set -- "$@" --uses "$OUT/ahead-start.uses"; fi
                run "ahead-late-three-long-$n-$arm-$start" "$P/target/release/examples/speculate" "$@"
            done
        done
    done ;;
ahead-longer)
    # `ahead-control` had two pairs at 4,096 tokens. Eight more, on three other texts and new seeds.
    P=${AHEAD:?}/modules/apple-m5-pro/qwen4/compute
    git -C "$AHEAD" checkout -q --detach "${START:?}" && (cd "$P" && cargo build --release --locked --example speculate) || exit 1
    run ahead-warm-up "$P/target/release/examples/speculate" "$MODEL" "${DRAFT:?}" "$OUT/three-code-prose.txt" 1024 --arms 1x4r
    n=0
    for three in prose-code codenew-prosenew prosenew-codenew code-prose; do
        for order in "none twin256 two256" "two256 twin256 none"; do
            n=$((n + 1))
            for arm in $order; do
                set -- "$MODEL" "$DRAFT" "$OUT/three-$three.txt" 4096 --seed $((n * 100 + 2000))
                case $arm in two*) set -- "$@" --arms "1x4r@next-block:misses=4:most=2:first=256" ;; *) set -- "$@" --arms 1x4r ;; esac
                cp "$OUT/saved.uses" "$OUT/ahead-start.uses"
                run "ahead-longer-three-$three-$n-$arm-saved" "$P/target/release/examples/speculate" "$@" --uses "$OUT/ahead-start.uses"
            done
        done
    done ;;
joint-shapes)
    # Issue 317: the commit of the shapes and the one before it, two requests at once, without the head and with it.
    proto=${TOOLS:?}/benchmarks/results/omnicoder-m5-pro-v5/protocol; works=()
    for one in old=d1f06d86 new=f0ded577; do
        work=/private/var/tmp/lwie-shapes-${one%=*}
        [ -e "$work/builds.json" ] || "${BENCHPY:?}" -B "$proto/battery.py" "$work" build --revision "${one#*=}" --model "$GGUF" --head "$HEAD" || exit 1
        works+=("$work")
    done
    "$BENCHPY" -B "$ROOT/benchmarks/results/beta-forms/joint_shapes.py" "$proto" run "${works[@]}"; code=$?
    "$BENCHPY" -B "$ROOT/benchmarks/results/beta-forms/joint_shapes.py" "$proto" compare "${works[@]}" | tee "$OUT/joint-shapes.txt"
    exit $code ;;
ahead-deep)
    # Issue 314: the read-ahead of the final commit after prompts of 32,000 and 98,000 tokens, with the control twice.
    # Each result has the time, the missing experts and the kept tokens of every pass, and the guesses read, used and late.
    P=${AHEAD:?}/modules/apple-m5-pro/qwen4/compute
    git -C "$AHEAD" checkout -q --detach "${DEEP:-49b680a8}" && (cd "$P" && cargo build --release --locked --example speculate) || exit 1
    for length in 32000 98000; do
        cut -d' ' -f1-$length "${LONG:?}" > "$OUT/deep-$length.txt"
        for n in 1 2 3 4; do
            if ((n % 2)); then order="none twin256 two256"; else order="two256 twin256 none"; fi
            for arm in $order; do
                set -- "$MODEL" "${DRAFT:?}" "$OUT/deep-$length.txt" 1024 --seed $((n * 100))
                case $arm in two*) set -- "$@" --arms "1x4r@next-block:misses=4:most=2:first=256" ;; *) set -- "$@" --arms 1x4r ;; esac
                cp "$OUT/saved.uses" "$OUT/ahead-start.uses"
                run "ahead-deep-$length-$n-$arm" "$P/target/release/examples/speculate" "$@" --uses "$OUT/ahead-start.uses"
            done
        done
    done ;;
ahead-control)
    # The control twice beside the smallest and the best form of `ahead-start`, with the saved uses, then replies of 4,096 tokens.
    P=${AHEAD:?}/modules/apple-m5-pro/qwen4/compute
    git -C "$AHEAD" checkout -q --detach "${START:?}" && (cd "$P" && cargo build --release --locked --example speculate) || exit 1
    run ahead-warm-up "$P/target/release/examples/speculate" "$MODEL" "${DRAFT:?}" "$OUT/three-code-prose.txt" 1024 --arms 1x4r
    for tokens in 1024 4096; do
        n=0
        for order in "none twin128 one128 two256" "two256 one128 twin128 none"; do
            n=$((n + 1))
            for three in code-prose prose-code codenew-prosenew prosenew-codenew; do
                [ $tokens = 4096 ] && [ $three != code-prose ] && continue
                for arm in $order; do
                    set -- "$MODEL" "$DRAFT" "$OUT/three-$three.txt" $tokens --seed $((n * 100 + 1000))
                    case $arm in one*) set -- "$@" --arms "1x4r@next-block:misses=4:first=128" ;; two*) set -- "$@" --arms "1x4r@next-block:misses=4:most=2:first=256" ;; *) set -- "$@" --arms 1x4r ;; esac
                    cp "$OUT/saved.uses" "$OUT/ahead-start.uses"
                    run "ahead-control$tokens-three-$three-$n-$arm-saved" "$P/target/release/examples/speculate" "$@" --uses "$OUT/ahead-start.uses"
                done
            done
        done
    done ;;
ported-long)
    # The same rules in replies of 1,024 tokens, where a guess has more time to lose. Needs what `ported` left built.
    P=${AHEAD:?}/modules/apple-m5-pro/qwen4/compute
    git -C "$AHEAD" checkout -q --detach eab6ce4c && (cd "$P" && cargo build --release --locked --example speculate) || exit 1
    n=0
    for order in "none one two" "two one none"; do
        n=$((n + 1))
        for pair in "$OUT"/pair-*.txt; do
            for arm in $order; do
                for start in cold saved; do
                    set -- "$MODEL" "${DRAFT:?}" "$pair" 1024 --seed $((n * 100))
                    case $arm in none) set -- "$@" --arms 1x4r ;; one) set -- "$@" --arms 1x4r@next-block:misses=4 --ahead 16 ;; two) set -- "$@" --arms 1x4r@next-block:misses=4:most=2 --ahead 16 ;; esac
                    [ $start = cold ] || set -- "$@" --uses "$OUT/saved.uses"
                    run "ported-long-$(basename "$pair" .txt)-$n-$arm-$start" "$P/target/release/examples/speculate" "$@"
                done
            done
        done
    done ;;
passes)
    "$Q4/target/release/examples/speculate" "$MODEL" "${DRAFT:?}" "${SEQUENCES:?}" 1024 --arms "${ARMS:-1x4}" > "$OUT/passes.jsonl" 2> "$OUT/passes.err" ;;
recurrent)
    for line in 0 1 2; do
        run "recurrent-$line" "${OLD:?}/modules/apple-m5-pro/qwen4/compute/target/release/examples/verify_pass" \
            "$MODEL" undecided "${SEQUENCES:?}" --line $line --rows 2,3,5,6,7,8
    done ;;
*) echo "Unknown step $1" >&2; exit 2 ;;
esac
