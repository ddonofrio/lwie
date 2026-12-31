# Checking the compute library

Follow the [target guide](../DEVELOPMENT.md). From this directory use a stable Rust toolchain, Apple command line tools and the M5 Pro for the device checks.

```sh
cargo test --locked
cargo test --locked --test mtp
swift tests/delta_output_metal.swift src/delta_output.metal
swift tests/delta_chain_metal.swift src
swift tests/attention_chain_metal.swift src
swift tests/attention_chunked_metal.swift src
```

For tokenizer and chat parity set `LWIE_TEST_GGUF` to the local OmniCoder-9B Q8_0 path and run these individually.

```sh
cargo test --locked --release --test local_tokenizer -- --ignored
cargo test --locked --release --lib sampling_chat_format_matches_the_reference_engine -- --ignored
```

The remaining ignored tests target specific models, external fixtures and device conditions. Select each explicitly after checking its requirements. Keep the final newlines of text fixtures intact because token positions depend on every byte.

## Add a pipeline

[One catalogue](src/pipelines.rs) lists the pipelines of the main Metal library. Each row gives a kernel, its features, its entry point, its source and the threads of a group. The table, the numbers of the pipelines and the lookup by kernel come from the rows, so a new kernel takes one row and its name in `metal::Kernel`. A kernel without a row does not compile. The order of the rows is the order of the source. Kernels of the libraries that compile apart, such as the FP16 prefill, stay in [the native encoder](src/native_encoder.rs).

Add the same pipeline by hand to [the golden list](tests/fixtures/pipelines.txt), and the kernel to the `kernels` list of the test, which compares both with the catalogue. The test needs no Metal device. [The contributor checks](../../../../scripts/README.md) run it with the default features on macOS and in eight feature sets on Linux.

```sh
cargo test --locked --lib pipelines
```

## Check prompt prefixes

The plan and the encoded blocks have unit tests that need no model. On an idle M5 Pro, set `LWIE_TEST_GGUF` to OmniCoder-9B Q8_0 and `LWIE_MTP_GGUF` to the [prediction head](../../../../benchmarks/omnicoder-mtp.md), then compare a resumed prompt with a whole one bit by bit.

```sh
cargo test --locked --release --lib a_resumed_prompt_leaves -- --ignored --test-threads=1 --nocapture
```

Measure the first token of a follow-up prompt through the SDK from the repository root. The arguments are the first prompt's length, the follow-up's length, the outputs and the number of mirrored pairs. Run `control` first: both arms then process whole prompts, and their difference is the noise. `sampled` replaces greedy decoding with the recommended sampler and a fixed seed. A load includes the prediction head beside the model, and `plain` leaves it out.

```sh
cargo run --release -p lwie --example prefix -- MODEL.gguf INPUT.json 10000 10500 64 10 control
cargo run --release -p lwie --example prefix -- MODEL.gguf INPUT.json 10000 10500 64 10
cargo run --release -p lwie --example prefix -- MODEL.gguf INPUT.json 10000 10500 64 10 sampled
```

Each arm prints four prompts. `cold` allocates the memory of the copies, `reset` drops them, `first` shares nothing and finds the memory in place, and `follow_up` extends `first`. The run fails when the arms differ in an ID or a byte. Repeat it with `1800 2600`, which crosses the block width and runs in full by design, and with `100000 100500`.

The second example goes through the chat template. A conversation with separate system, query and prompt ends takes three copies. A tool result, a new query and another conversation with the same system text then resume from one copy each. An embedding drops the prefix, so the same conversation then runs in full and its next turn resumes again. It takes the pair count and the same modes, and `legacy` selects the legacy attention reader, which processes whole prompts when the head is loaded. It fails on a different output or an unexpected `cached_tokens`.

```sh
cargo run --release -p lwie --example prefix_chat -- MODEL.gguf 5
cargo run --release -p lwie --example prefix_chat -- MODEL.gguf 1 legacy
```

## Check the hidden state for embeddings

Set `LWIE_TEST_GGUF` to OmniCoder-9B Q8_0 and `LWIE_MTP_GGUF` to its [prediction head](../plugin/README.md#multi-token-prediction). Run the three checks on an idle Apple M5 Pro.

```sh
cargo test --locked --release --lib hidden_state_ -- --ignored --test-threads=1 --nocapture
```

Require bit-identical vectors up to 16 IDs and a cosine similarity of at least 0.999 above, equal Metal allocation and unchanged generated IDs, also with the head loaded and drafting.

## Check the token scores

Set `LWIE_TEST_GGUF` to OmniCoder-9B Q8_0 and run the check on an idle Apple M5 Pro. It has not run yet.

```sh
cargo test --locked --release --lib sampling_scores_equal_the_rows_of_a_pass -- --ignored --test-threads=1 --nocapture
```

Require `failures=0`. The check compares `NativeModel::scores` bit by bit with the scores of a verification pass and with those that the pruned selection left, after prompts of 13 and 3,100 IDs, greedy and with two samplers. It repeats each token from its row, and requires the same reply and the same Metal allocation as without the call. Then it reads the short reply again, one ID at a time, and requires the same rows with each sampler.

## Check short prompts

Set `LWIE_TEST_GGUF` to OmniCoder-9B Q8_0 and run each check alone on an idle Apple M5 Pro.

```sh
for check in \
  short_prompt_passes_match_plain_steps_bit_for_bit \
  short_prompt_vectors_stay_within_the_embedding_tolerance \
  short_prompt_routes_measure \
  short_prompt_remainders_measure \
  short_prompt_long_tails_measure
do
  cargo test --locked --release --lib "$check" -- --ignored --test-threads=1 --nocapture || exit 1
done
```

Require bit-identical passes, vectors within the tolerance and unchanged generated IDs. The measurement prints the median time of each route by prompt size. Keep `SHORT_PROMPT` at the largest size where the passes win. Below 257 IDs only embeddings take the padded tail and FP16 operands, because both change some generated tokens. Longer generation prompts take both ([forms](#check-the-prompt-forms)). Compare generation with `main` over 1,024 tokens after any change to its routes. The long measurement runs the former route twice; the difference between those two is the noise.

## Check the prompt forms

`LWIE_PROMPT_FORMS` names the [forms of the prompt pass](src/prompt_forms.rs) that a session takes, with commas between them. Without it a session takes all of them, and `none` takes none. Set `LWIE_TEST_GGUF` to OmniCoder-9B Q8_0 and run each check alone on an idle Apple M5 Pro.

```sh
for check in \
  panel_kernels_serve_only_with_the_bits_of_the_usual_ones \
  exact_prompt_forms_leave_the_same_bits \
  exact_prompt_forms_leave_the_same_bits_in_long_prompts \
  exact_prompt_forms_leave_the_same_bits_in_a_full_context \
  exact_prompt_forms_leave_the_same_bits_before_a_draw_and_under_a_rule \
  an_exact_end_is_as_near_to_plain_steps \
  a_padded_tail_keeps_the_bits_of_a_padded_rest \
  the_recurrence_in_blocks_follows_the_formulas_as_the_steps_do \
  the_recurrence_in_blocks_is_as_near_to_plain_steps \
  prompt_forms_measure
do
  cargo test --locked --release --lib "$check" -- --ignored --test-threads=1 --nocapture || exit 1
done
```

The first check also breaks each panel kernel and requires that the session refuses it. Require equal state, caches, scores and replies from the four bit checks. Set `LWIE_FORMS_BITS=exact` to compare only the forms that keep the bits, together, with the plain path in the first two. `end_pass` changes the last positions, so `an_exact_end_is_as_near_to_plain_steps` measures its distance from plain steps instead. Two more checks do that for `recurrent_blocks`: one for its kernels on the inputs of a real prompt, against the formulas in FP64, and one for the state after twelve lengths. Compare long replies token by token too before a change to either form. The measurement alternates the arms in one process and times the usual pass twice. Set `LWIE_FORMS_TOKENS`, `LWIE_FORMS_ARMS` and `LWIE_FORMS_VISITS` to change its lengths, arms and visits. `LWIE_FORMS_BLOCKS` sets the blocks that share an expansion.

## Check the memory between requests

Set `LWIE_TEST_GGUF` to OmniCoder-9B Q8_0 and `LWIE_MTP_GGUF` to its prediction head, on an idle Apple M5 Pro.

```sh
for check in a_model_unloads_during_a_beat idle_request_measure; do
  cargo test --locked --release --lib "$check" -- --ignored --test-threads=1 --nocapture || exit 1
done
```

The first loads and drops a model 100 times at different moments of a beat (`LWIE_UNLOADS`). The second times requests after pauses with only the weights in a residency set (`main`) and as served (`beat`). `LWIE_IDLE_TOKENS`, `LWIE_IDLE_SECONDS`, `LWIE_IDLE_ARMS`, `LWIE_IDLE_VISITS` and `LWIE_IDLE_CONTEXT` change its lengths, pauses, arms, visits and context. Compare the memory of the process, its processor time and the idle power on a loaded daemon.

## Check paired generation defaults

Set `LWIE_TEST_GGUF` to OmniCoder-9B Q8_0. Run the three device checks sequentially on an idle Apple M5 Pro with the standard features.

```sh
unset LWIE_FIRST_PROJECTION_CACHE LWIE_PAIRED_SAMPLING
for check in \
  plain_pairs_reuse_layer_zero_outputs_and_survive_prefill_reuse \
  production_pair_uses_prepared_sampler_and_keeps_exact_ids_and_scores \
  pair_defaults_follow_both_setup_orders_and_explicit_controls
do
  cargo test --locked --release --lib "$check" -- --ignored --test-threads=1 --nocapture || exit 1
done
```

Require exact token and score parity, cache invalidation across prefill, both setup orders and per-session controls. For performance qualification compare both defaults with each technique alone and with full recomputation. Hold both independent prompts, capacity, seed, sampler and output budget fixed. Report counter deltas for each first and reset visit. Keep this two-lane sampling experiment separate from single-request greedy measurements.

## Check prompt block widths

Set `LWIE_TEST_GGUF` to OmniCoder-9B Q8_0, `LWIE_MTP_GGUF` to its [prediction head](../plugin/README.md#multi-token-prediction) and `LWIE_TEST_PROMPT_IDS` to a file with an array of at least 6,162 token IDs. Run each check alone on an idle Apple M5 Pro.

```sh
for check in \
  fused_up_reuses_full_block_input_without_changing_prefill \
  fused_ffn_rms_writes_exact_half_input_for_full_blocks \
  compact_prefill_reuses_workspace_without_changing_live_state \
  dedicated_four_row_prefill_preserves_pair_readiness_carry_and_tails \
  compact_prefill_matches_disjoint_prefill_when_feeding_the_head \
  blocked_prefill_feeds_the_head_without_changing_the_trunk
do
  cargo test --locked --release --lib "$check" -- --ignored --test-threads=1 --nocapture || exit 1
done
cargo test --locked --release --lib --no-default-features \
  --features prefill-fp16,attention-matrix,recurrent-gates-fused,kv-shared \
  wide_blocks_leave_the_fp16_route_bit_identical -- --ignored --test-threads=1 --nocapture
```

The last one needs a build without `vocab-prune`, which the default features turn on. With them the filter finds no test and reports success. Look for `1 passed`.

A check sets the width of a block with `set_prefill_width`. `blocked_prefill_feeds_the_head_without_changing_the_trunk` compares the prediction head's cache after a blocked prompt with the one of plain steps. With FP16 operands above 256 IDs it also lets plain steps of the head write its cache from the hidden rows that the blocks gave it, and requires that every row agrees within 0.5% of the largest value.

`fp16_prompt_rounding_by_position_and_length` shows how far an FP16 prompt is from the serial one at each eighth of it, and how far the first logits are. It needs the build without `vocab-prune` and `LWIE_TEST_LONG_IDS`, a file with as many IDs as the longest of `LWIE_TEST_LENGTHS`, which is `2900,10000,50000` by default. The serial prompt goes token by token, so 50,000 IDs take long.

```sh
LWIE_TEST_LONG_IDS="$IDS_100K" cargo test --locked --release --lib --no-default-features \
  --features prefill-fp16,attention-matrix,recurrent-gates-fused,kv-shared \
  fp16_prompt_rounding_by_position_and_length -- --ignored --test-threads=1 --nocapture
```

## Measure shared weight expansions

The FP16 prefill expands each tensor once for up to four neighbouring prompt blocks, or eight in prompts of 10,000 to 50,000 tokens and of 90,000 or more. The first of these ranges needs a session of one sequence, a prompt that runs whole and room for the memory, and goes back to four otherwise. With the prediction head and three prefix copies loaded, prompts of 7,169 to 32,000 tokens share between three and those from 90,000 on between six, which keeps the memory limit. `set_shared_prompt_blocks(1)` expands the weights for every block. [SPLASH-02](../../../../.agents/investigations/splash-02.md) holds the measurements. Run these steps one at a time on an idle Apple M5 Pro. Set `LWIE_TEST_GGUF` to OmniCoder-9B Q8_0, and `IDS_10K` and `IDS_100K` to the ID arrays of the 10K and 100K code prompts.

```sh
check=shared_prompt_blocks_report_outputs_and_prompt_time
# 1. Outputs, live state and memory, 1,024 outputs each. No times.
LWIE_TEST_PREFIXES=300,500,1000,2048,2500 LWIE_TEST_LONG_IDS="$IDS_10K" cargo test --locked --release --lib "$check" -- --ignored --test-threads=1 --nocapture
# 2. Eight matched rounds, in a process that generates no text.
LWIE_TEST_PREFIXES=300,500,1000,2048,2500 LWIE_TEST_OUTPUTS=0 LWIE_TEST_ROUNDS=8 LWIE_TEST_LONG_IDS="$IDS_10K" cargo test --locked --release --lib "$check" -- --ignored --test-threads=1 --nocapture
# 3. The same pair at 100K.
LWIE_TEST_FIXTURES=0 LWIE_TEST_OUTPUTS=128 LWIE_TEST_LONG_IDS="$IDS_100K" cargo test --locked --release --lib "$check" -- --ignored --test-threads=1 --nocapture
LWIE_TEST_FIXTURES=0 LWIE_TEST_OUTPUTS=0 LWIE_TEST_ROUNDS=4 LWIE_TEST_LONG_IDS="$IDS_100K" cargo test --locked --release --lib "$check" -- --ignored --test-threads=1 --nocapture
```

`LWIE_TEST_ARMS` takes a comma-separated list of `shared` followed by a number of blocks (`shared0`, the default, selects it as the engine does), and `wide` for blocks of 4,096 positions. The output runs compare each arm with `staged`, greedily and with the recommended sampler at a fixed seed: the first different token, the live state and the workspace that exists while the prompt runs. Require equal outputs and state. The same untimed prompt precedes every timed one. `staged` runs as two arms, and the spread of `staged_again` is the noise. Accept a gain only when that noise is at most one fifth of it.
