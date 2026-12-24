# Keep the memory of dropped prefix copies

A review of [pull request 33](https://github.com/ddonofrio/lwie/pull/33) found that every request without a shared prefix released the copies of the recurrent state and allocated them again while its prompt ran. That cost fell on the time to first token of the case that gains nothing. [The session](../../modules/apple-m5-pro/qwen3.5/compute/src/native_prefix.rs) now keeps the buffers across a reset and drops only their contents. Setting `prefix_snapshots` to 0 still releases them.

[The SDK comparison](../../sdk/examples/prefix.rs) gained a control mode that measures noise, a mode with the recommended sampler, token times and a failure when the arms differ in an ID or a byte. [PREFIX-01](../investigations/prefix-01.md) states the noise budget and the extra prompt lengths.

The second review asked for a check through the plugin. [The chat example](../../sdk/examples/prefix_chat.rs) renders conversations that take three copies and checks what each follow-up reuses. A request that must process its whole prompt now keeps the memory of the copies too.

Prompt blocks can now [share weight expansions](2026-12-23-packed-prompt-operands.md), and then the next block updates a layer before the previous block runs the layer after it. No moment between two blocks holds every recurrent state of one position. Each recurrent layer therefore copies its own state right after the update, inside the block. A resumed prompt reserves shared memory only for the blocks that it runs. Near the limit of the working set the copies come first, because they save later prompts more than sharing saves this one, and the prompt then runs without sharing.

The branch now holds the automatic count of shared blocks. With three copies the expected peak is at the memory limit near 9,000 tokens, so PREFIX-01 says how to measure it and what to do above it.

Merged with [embeddings](2026-12-23-qwen-embeddings.md) and [short prompts](2026-12-23-short-prompts.md). Copies stay at full blocks, and the new padded tail only runs after them. An embedding resets the session, so it drops the prefix of the last conversation. The chat example checks that too.

Validation on Linux: `./scripts/check`, the compute unit tests that build there, and type checks for `aarch64-apple-darwin`. No Metal code ran. The device checks and measurements remain open. This note extends [the first one](2026-12-23-prefix-reuse.md).
