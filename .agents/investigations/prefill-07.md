# PREFILL-07 · Find why five prompt checks fail on the device

**Status.** Confirmed · **Stage.** Measured · **Scope.** Device checks of the Qwen3.5 prompt path on Apple M5 Pro · **Opened.** 2026-12-24

## Reason

Pull request 32 ran the device checks and found five that fail, in the same way at `19436cb`, before its change. [Issue 134](https://github.com/ddonofrio/lwie/issues/134) lists them with their errors.

## Explanation

**Four checks ran at another block width.** They set it through the environment variable `LWIE_PREFILL_WIDTH`, which no code reads. `NativeModel::set_prefill_width` holds the setting, already in the first commit that has these checks here. Every case therefore ran at the automatic width, 2,048 for prompts above 2,048 IDs. The counts in the errors follow from that:

| Case | Wanted | Ran as | Count |
| --- | --- | --- | --- |
| 2,113 IDs, width 1,024 | no block of 2,048 | one block of 2,048 | 31 reused inputs, expected 0 |
| 4,118 IDs, width 4,096 | one block of 4,096 | two blocks of 2,048 | 2 × 31 = 62 fused activations, expected 0 |
| 6,145 IDs, width 4,096 | 4,096 and a tail of 2,048 | three blocks of 2,048 | 3 × 24 = 72 state updates, expected 2 × 24 = 48 |

Two more checks set the variable and passed without testing what they name. `wide_blocks_leave_the_fp16_route_bit_identical` compared the width of 2,048 with itself. `compact_prefill_matches_disjoint_prefill_when_feeding_the_head` never ran a block of 4,096.

**The fifth compares the head's cache with the serial one.** With 2,900 IDs and FP16 operands one row differs by 12.5% of the largest value, and the limit is 5%. Two explanations:

1. The head's own work in an FP16 block is wrong or too coarse at that row.
2. The trunk's FP16 rounding moves the hidden state that the head reads, and the head repeats the difference.

The test gives the head the same input on both sides. In the check only, the blocks of the FP16 route keep the final hidden rows that they hand to the head. Plain steps of the head then write every row again from those, so what differs is the head's own arithmetic. A limit there fails the check, for any row. A row that is far from the serial prompt but near those steps repeats the trunk. The check prints it with its neighbours, and with how far the trunk's last keys and values are at the position before. If the trunk explains a row, the head's distance follows the trunk's.

**Limits.** The head against its own steps may differ by 0.5%, and the trunk against the serial one by 40%, of the largest value. They are about ten times and twice the largest shares measured on the device, 0.043% and 19.01%. A gap between the fed blocks, or a row that no block kept, also fails.

A prompt that ends at the far row was the first idea. The peer review showed that it proves nothing: up to position 2,048 it has no block of 2,048, so its trunk takes other blocks.

**Prediction.** The first four pass with the width set through the engine. The fifth shows the second explanation.

## Evidence

- Code: `check_full_block_ffn_input`, `compact_prefill_checks::case` and `wide_blocks_leave_the_fp16_route_bit_identical` in [native_model.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs), [prefill_delta_four_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_delta_four_check.rs), `blocked_prefill_feeds_the_head_without_changing_the_trunk` in [mtp_session.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_session.rs)
- Commands: [Check prompt block widths](../../modules/apple-m5-pro/qwen3.5/compute/DEVELOPMENT.md#check-prompt-block-widths)
- Every other `LWIE_` variable that a check sets is read by the code or by a test.
- On the Mac mini (Apple M5 Pro), 2026-12-27, at `df2f6069` with OmniCoder-9B Q8_0: all seven pass, with the first limits of 5% and 25%. The last one took 289 s, each other one 12 to 24 s.
- `wide_blocks_leave_the_fp16_route_bit_identical` is not in a build with the default features, because they turn `vocab-prune` on. The filter then finds no test and reports success. Built without it, the recurrent state, the cache and the logits have equal bits at widths of 1,024 and 2,048, with 3,000 and 6,000 IDs. It printed that and required only the first ID. Now it requires the bits too.
- The head and the trunk with FP16 operands, largest shares:

| IDs | Head against its own steps | Trunk against the serial one | Rows of the head over 5% from the serial ones |
| ---: | ---: | ---: | ---: |
| 300 | 0.043% | 0.82% | 0 |
| 600 | 0.043% | 2.04% | 0 |
| 1,100 | 0.043% | 2.78% | 0 |
| 2,900 | 0.043% | 19.01% | 2 |

- The two rows are 2,790 and 2,791. At 2,790 the head is 12.55% from the serial one and 0.04% from its own steps, and the trunk at the position before is 19.01% away.
- **Missing.** No run yet with the final limits. They are looser for the trunk and tighter for the head than those that passed, and every measured share is inside them.

## History

- 2026-12-24 · Opened. Cause of four found by reading, and a test written that separates the causes of the fifth.
- 2026-12-24 · Peer review approved the first four and found that the test of the fifth compared different trunks. It now gives the head the same hidden rows.
- 2026-12-24 · Second review approved that form. Its two guards are in: a kept row cannot come from an earlier run, and the trunk's distance has a limit.
- 2026-12-27 · Ran on the device. Both predictions hold.

## Decision

The code of the prompt path was right in all five cases. Four checks tested another width than they named, and in the fifth the head repeats the FP16 rounding of the trunk. [PREFILL-03](prefill-03.md) keeps its claim that the widths have equal bits, now tested.

## Next step

[Issue #239](https://github.com/ddonofrio/lwie/issues/239) asks whether the 19.01% is one row or a trend. `fp16_prompt_rounding_by_position_and_length` in [native_model.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs) prints the share by position at 2,900, 10,000 and 50,000 IDs, with the error of each row against its own size, and compares the first logits. **Fixed before the run:** it is a trend if the median share of the last eighth of 50,000 IDs is over twice that of the second eighth, in the keys or in the values. A row whose parts nearly cancel is far smaller than the median row and has a large error against its own size. It has not run.
