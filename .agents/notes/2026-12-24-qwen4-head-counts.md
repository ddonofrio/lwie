# Count what the bounds read on the real Qwen4 head

[The bounds of the Qwen4 head](2026-12-24-qwen4-head-bounds.md) had no count on the real model. This change records it in [the note on the head](../../modules/apple-m5-pro/qwen4/head.md#results-on-the-real-head) and in [QWEN4-17](../investigations/qwen4-17.md), and answers [issue #51](https://github.com/ddonofrio/lwie/issues/51). No code changed.

## Outcome

The 20 best tokens can be selected exactly without reading the whole head. The best routes read 67% of its bytes for a pass of 1 row and 74% for 16 rows. If full scoring reads at the stated memory bandwidth, that is worth at most 0.45 ms and 0.35 ms per pass. The tokens of the previous step are poor seeds, and even ideal seeds would add less than one point in the long texts.

## Validation

[The program](../../modules/apple-m5-pro/qwen4/compute/examples/head_bounds.rs) ran on the Mac mini at `d9fe5ed`, on the CPU, with no other measurement running. It compared 126 selections in a short timed run, 2,055 in the short texts and 12,286 in the long ones with the recorded `top20.tsv`, and all were equal. It stops if a bound loses one of the 20 tokens, and it did not stop. The runs took 35 seconds, 8 minutes and 47 minutes.

The build used a worktree inside the main checkout, so its copy of the crate's `Cargo.toml` had an empty `[workspace]` table. The source was the one of the commit.

The long record joins four recordings of the [scalar reference](2026-12-24-qwen4-reference.md). The first two only fit the directions.

## Open work

No kernel with a bound exists in the engine and nothing was timed. [Issue #97](https://github.com/ddonofrio/lwie/issues/97) holds the trial, with [the head of the engine](2026-12-24-qwen4-head.md) as its control.
