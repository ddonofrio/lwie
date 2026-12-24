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

The test is a prompt that ends at the far position. Its last ID never joins a block, so plain steps write that row of the head after the same trunk route. Rows that agree within 5% refute the first explanation. The trunk's own difference at the position before is printed beside it. The blocks of the shorter prompt end elsewhere, so its last few positions can take other widths than in the long one.

**Prediction.** The first four pass with the width set through the engine. The fifth shows the second explanation.

## Evidence

- Code: `check_full_block_ffn_input`, `compact_prefill_checks::case` and `wide_blocks_leave_the_fp16_route_bit_identical` in [native_model.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs), [prefill_delta_four_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_delta_four_check.rs), `blocked_prefill_feeds_the_head_without_changing_the_trunk` in [mtp_session.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp_session.rs)
- Commands: [Check prompt block widths](../../modules/apple-m5-pro/qwen3.5/compute/DEVELOPMENT.md#check-prompt-block-widths)
- Every other `LWIE_` variable that a check sets is read by the code or by a test.
- **Missing.** The changed checks compile for Apple silicon and have not run on the device. The figures of `wide_blocks_leave_the_fp16_route_bit_identical` at two real widths are unknown.

## History

- 2026-12-24 · Opened. Cause of four found by reading, and a test written that separates the causes of the fifth.

## Next step

Run the seven checks on the device. If the head differs from plain steps on the same route, look at `eh_proj` and the two cache projections of a block with FP16 operands. If the two widths differ in bits, correct [PREFILL-03](prefill-03.md), which says that they do not.
