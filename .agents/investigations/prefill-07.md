# PREFILL-07 · Find why five prompt checks fail on the device

**Status.** Open · **Stage.** Analysis · **Scope.** Device checks of the Qwen3.5 prompt path on Apple M5 Pro · **Opened.** 2026-12-24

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

**Limits.** The head against its own steps may differ by 5%, and the trunk against the serial one by 25%, of the largest value. Both numbers are provisional and not derived. The check prints the largest share of each. The first run on the device sets them, near ten times the head's share and near twice the trunk's, and this entry then records the measured shares. A gap between the fed blocks, or a row that no block kept, also fails.

A prompt that ends at the far row was the first idea. The peer review showed that it proves nothing: up to position 2,048 it has no block of 2,048, so its trunk takes other blocks.

**Prediction.** The first four pass with the width set through the engine. The fifth shows the second explanation.

## Evidence

- Code: `check_full_block_ffn_input`, `compact_prefill_checks::case` and `wide_blocks_leave_the_fp16_route_bit_identical` in [native_model.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs), [prefill_delta_four_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_delta_four_check.rs), `blocked_prefill_feeds_the_head_without_changing_the_trunk` in [mtp_session.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_session.rs)
- Commands: [Check prompt block widths](../../modules/apple-m5-pro/qwen3.5/compute/DEVELOPMENT.md#check-prompt-block-widths)
- Every other `LWIE_` variable that a check sets is read by the code or by a test.
- **Missing.** The changed checks compile for Apple silicon and have not run on the device. The figures of `wide_blocks_leave_the_fp16_route_bit_identical` at two real widths are unknown.

## History

- 2026-12-24 · Opened. Cause of four found by reading, and a test written that separates the causes of the fifth.
- 2026-12-24 · Peer review approved the first four and found that the test of the fifth compared different trunks. It now gives the head the same hidden rows.
- 2026-12-24 · Second review approved that form. Its two guards are in: a kept row cannot come from an earlier run, and the trunk's distance has a limit.

## Next step

Run the seven checks on the device and set the two limits from what they print. If the head differs from its own steps on the same rows, look at `eh_proj` and the two cache projections of a block with FP16 operands. If the two widths differ in bits, correct [PREFILL-03](prefill-03.md), which says that they do not.
