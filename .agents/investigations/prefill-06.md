# PREFILL-06 · Shorten the time of short prompts

**Status.** Open · **Stage.** Prototype · **Scope.** Prompts below about 1,000 positions, Qwen3.5 on Apple M5 Pro · **Opened.** 2026-12-23

## Reason

The [embeddings measurements](embed-01.md) found LWIE slower than llama.cpp on short texts: 444 ms against 52 ms at 16 IDs, 518 ms against 135 ms at 128 and 595 ms against 469 ms at 512. Short texts are the usual embeddings request, and generation takes the same prompt route. The LWIE figures come from the SDK and the llama.cpp figures from HTTP under memory pressure, so the ratios are indicative.

## Explanation

Read from code at `ee2c427`, not yet confirmed by a stage profile:

- **2 to 16 IDs run as plain steps.** `advance` starts blocks at `prefill::MIN_PROMPT` (17). Sixteen steps at about 28 ms give the measured 444 ms.
- **Every block repacks every weight matrix.** Up to 256 IDs, `Workspace::project_layout` transposes each Q8_0 matrix into scratch before the product, whatever the block's width. From 257 IDs the FP16 route expands each matrix instead. The cost per block hardly depends on the number of positions.
- **The last partial tile was a block of its own.** 128 IDs ran as a block of 96, a padded block of 32 with 31 live positions and one plain step, so the weights were packed twice.

Two changes follow, both by default.

1. **Exact passes for up to 32 IDs.** `Scratch::encode_prompt` uses the multi-position kernels of [SPEC-01](spec-01.md), which read each weight once for up to 16 positions without repacking and equal plain steps bit for bit. The pass ends at the final normalized row, with no snapshot, archive or scores. Its scratch adds 2.8 MB. The code comments priced a speculative pass of 8 at 1.6 plain steps and predicted 58.5 ms for 16. Prediction: 16 IDs in 50 to 60 ms. The limit of 32 is an estimate; the measurement below sets it.
2. **One padded tail.** The rest of a prompt after its full blocks is one block, padded to 32 positions. Prediction: one block's packing saved for most prompt lengths, up to about 200 ms.

Failure conditions: any bit difference between passes and plain steps, a changed generated ID with the merged tail, or a slower median at any measured size.

The merged tail changes which kernel and which CPU share compute the last positions of almost every longer prompt. The [second review](https://github.com/ddonofrio/lwie/pull/31#pullrequestreview-6480460609) therefore asked for equal output and time at long contexts, and for every remainder of 1 to 15 positions. `MIN_MERGED_PARTIAL` keeps the former rule for the remainders where padding loses.

An encoder that also feeds the MTP head keeps the former route for short prompts. The served path runs the prompt before the head starts, so its short prompts take the exact passes. [SPLASH-02](splash-02.md) shares one expansion between neighbouring blocks from 257 IDs, which also removes most of what the merged tail saves there. Its kernels that read packed weights lost and left the code. A product without expansion could still shorten prompts below about 500 IDs.

## Evidence

- Code: [native_model.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs), [speculate.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/speculate.rs) and [prefill.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs)
- Checks and measurement: [short_prompt_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/short_prompt_check.rs)
- **Missing.** Every device result for the two changes. They are type-checked only.

## History

- 2026-12-23 · Opened from the embeddings measurements, with both changes implemented and unmeasured.
- 2026-12-23 · Merged with multi-token prediction. A new device check follows short prompts with the prediction head and compares the output with plain steps.
- 2026-12-23 · Combined with the shared expansions of SPLASH-02. The padded tail is now one entry of the block list that groups share. The planning and memory layout tests pass on Linux in a copy of the crate; no device check has run.

## Next step

Run the [short prompt checks](../../modules/apple-m5-pro/qwen3.5/compute/DEVELOPMENT.md#check-short-prompts) on Apple M5 Pro. Give each length the route that wins there: set `SHORT_PROMPT` to the largest size at which the passes win, and compare the FP16 route below 257 IDs. Before dropping a route, check that no better form of it exists. Pin `mtp_head=off` in both arms to compare with the earlier figures. Then repeat the llama.cpp comparison at 16, 128 and 512 IDs without memory pressure.
