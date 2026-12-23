# Checking the compute library

Follow the [target guide](../DEVELOPMENT.md). From this directory use a stable Rust toolchain, Apple command line tools and the M5 Pro for the device checks.

```sh
cargo test --locked
cargo test --locked --test mtp
swift tests/delta_output_metal.swift src/delta_output.metal
swift tests/delta_chain_metal.swift src
swift tests/attention_chain_metal.swift src
```

For tokenizer and chat parity set `LWIE_TEST_GGUF` to the local OmniCoder-9B Q8_0 path and run these individually.

```sh
cargo test --locked --release --test local_tokenizer -- --ignored
cargo test --locked --release --lib sampling_chat_format_matches_the_reference_engine -- --ignored
```

The remaining ignored tests target specific models, external fixtures and device conditions. Select each explicitly after checking its requirements. Keep the final newlines of text fixtures intact because token positions depend on every byte.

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

## Compare prompt operands

The feed-forward products of the FP16 prefill have four operand choices: `Staged` (default), `Shared`, `Packed` and `Int8`. `Shared` applies to every FP16 product: up to the given number of neighbouring blocks read one expansion of each tensor. [SPLASH-02](../../../../.agents/investigations/splash-02.md) holds the hypotheses and their falsifiers. The ordinary test run compares both packed kernels with the scalar references on synthetic weights when the device offers the tensor operations.

Run the measurements in this order, one at a time, on an idle Apple M5 Pro. Set `LWIE_TEST_GGUF` to OmniCoder-9B Q8_0, and `IDS_10K` and `IDS_100K` to the ID arrays of the 10K and 100K code prompts.

```sh
# 1. Correctness. It must print "scalar references matched", not "skipped".
cargo test --locked --release --lib packed_products_match_the_scalar_references_in_every_layout -- --test-threads=1 --nocapture
# 2. Product rates. No model. Int8 under 1.3 times the FP16 product refutes 02b.
cargo test --locked --release --lib packed_products_report_rates_at_feed_forward_shapes -- --ignored --test-threads=1 --nocapture
# 3. Stage shares. stage_weights under 2% of prompt time refutes 02a.
LWIE_PREFILL_PROFILE=stages LWIE_TEST_OUTPUTS=1 LWIE_TEST_LONG_IDS="$IDS_10K" cargo test --locked --release --lib prefill_operands_report_outputs_and_prompt_time -- --ignored --test-threads=1 --nocapture
# 4. Outputs and memory from 256 tokens to 10K, 1,024 outputs each. No times.
LWIE_TEST_PREFIXES=256,512,1024,2048 LWIE_TEST_LONG_IDS="$IDS_10K" cargo test --locked --release --lib prefill_operands_report_outputs_and_prompt_time -- --ignored --test-threads=1 --nocapture
# 5. Eight matched rounds from 256 tokens to 10K, in a process that generates no text.
LWIE_TEST_PREFIXES=256,512,1024,2048 LWIE_TEST_OUTPUTS=0 LWIE_TEST_ROUNDS=8 LWIE_TEST_LONG_IDS="$IDS_10K" cargo test --locked --release --lib prefill_operands_report_outputs_and_prompt_time -- --ignored --test-threads=1 --nocapture
# 6. The same pair at 100K.
LWIE_TEST_FIXTURES=0 LWIE_TEST_LONG_IDS="$IDS_100K" cargo test --locked --release --lib prefill_operands_report_outputs_and_prompt_time -- --ignored --test-threads=1 --nocapture
LWIE_TEST_OUTPUTS=0 LWIE_TEST_ROUNDS=2 LWIE_TEST_FIXTURES=0 LWIE_TEST_LONG_IDS="$IDS_100K" cargo test --locked --release --lib prefill_operands_report_outputs_and_prompt_time -- --ignored --test-threads=1 --nocapture
```

The runs on the model compare `Staged` with `Shared(4)`. Set `LWIE_TEST_ARMS` to a comma-separated list of `shared` followed by a number of blocks, `wide` (blocks of 4,096), `packed` and `int8` to choose the arms. The output runs use each prompt greedily and with the recommended sampler at a fixed seed. They report the first output token that differs from `Staged`, whether the live state is bit-equal and the Metal allocation. Prompt times come from separate processes, because a prompt that follows a long generation gives a biased time. The same untimed prompt precedes every timed one. `Staged` runs as two arms: the spread of `staged_again` is the noise. Accept a gain only when that noise is at most one fifth of it. Read every length and block width on its own. A choice that wins at some lengths and loses at others is a candidate for a selection by length. Repeat a winning choice through the SDK with the module option `prefill` before any claim about the engine.
