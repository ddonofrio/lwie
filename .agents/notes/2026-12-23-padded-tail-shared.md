# Combine the padded prompt tail with shared expansions

[Shared expansions](2026-12-23-packed-prompt-operands.md) moved the choice of prompt blocks into a list that groups read. The [padded tail](2026-12-23-short-prompts.md) of short prompts changed the loop that this replaced. This merge puts the tail in `Plan::blocks` of the [prompt planner](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs): after the full blocks, the rest of a prompt is one entry whose storage is padded to a complete tile.

The entry never needs more storage than a full block, so it fits beside the first block of its group in both turn orders. The planning and layout tests confirm it, run on Linux in a copy of the crate with its macOS gates open. Both changes need their device checks on the combined code.
