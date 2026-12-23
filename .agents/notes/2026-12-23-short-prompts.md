# Shorten the time of short prompts

The embeddings measurements showed that LWIE took longer than llama.cpp on short texts. [PREFILL-06](../investigations/prefill-06.md) records the cause and the predictions.

Prompts of 2 to 32 IDs now run in exact passes of up to 16 positions, which don't repack the weights. The rest of a longer prompt now runs as one padded block instead of two. Generation and embeddings share both routes. The passes' scratch adds 2.8 MB to a loaded model.

The compute crate was type-checked for arm64 macOS on Linux. No device ran the change. The [device checks and the route measurement](../../modules/apple-m5-pro/qwen3.5/compute/src/short_prompt_check.rs) must pass before it merges, and the measurement sets the limit of 32.

The second peer review widened the checks to the default context, prompts past 49,152 positions and remainders of 1 to 15 positions, with a repeated control for the long timings.
