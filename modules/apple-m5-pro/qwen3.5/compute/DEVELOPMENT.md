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

## Check the hidden state for embeddings

Set `LWIE_TEST_GGUF` to OmniCoder-9B Q8_0 and `LWIE_MTP_GGUF` to its [prediction head](../plugin/README.md#multi-token-prediction). Run the three checks on an idle Apple M5 Pro.

```sh
cargo test --locked --release --lib hidden_state_ -- --ignored --test-threads=1 --nocapture
```

Require bit-identical vectors up to 16 IDs and a cosine similarity of at least 0.999 above, equal Metal allocation and unchanged generated IDs, also with the head loaded and drafting.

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

Require bit-identical passes, vectors within the tolerance and unchanged generated IDs. The measurement prints the median time of each route by prompt size. Keep `SHORT_PROMPT` at the largest size where the passes win. Only embeddings take the padded tail and FP16 operands below 257 IDs, because both change some generated tokens. Compare generation with `main` over 1,024 tokens after any change to its routes. The long measurement runs the former route twice; the difference between those two is the noise.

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

## Measure shared weight expansions

The FP16 prefill expands each tensor once for up to four neighbouring prompt blocks, or eight in prompts of 90,000 tokens or more. `set_shared_prompt_blocks(1)` expands the weights for every block. [SPLASH-02](../../../../.agents/investigations/splash-02.md) holds the measurements. Run these steps one at a time on an idle Apple M5 Pro. Set `LWIE_TEST_GGUF` to OmniCoder-9B Q8_0, and `IDS_10K` and `IDS_100K` to the ID arrays of the 10K and 100K code prompts.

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
