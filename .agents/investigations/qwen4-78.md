# QWEN4-78 · Can the mixes of a Qwen4 prompt take half their time?

**Status.** Confirmed · **Stage.** Used by default · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompts of 4,000 and 32,000 tokens · **Opened.** 2026-12-25

## Reason

[Issue #175](https://github.com/ddonofrio/lwie/issues/175). The mixes took 379 ms of a prompt of 4,000 tokens ([QWEN4-43](qwen4-43.md)), against a target of about 180.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Of a prompt of 4,000 tokens, the norm of the mixes takes 97 ms, the gated sum of the streams 76, the large product down 106, the products up 100, and the low rows 2 |
| Mechanism | A mix goes over its streams of 16,384 or 32,768 bytes a row several times: it stores them, norms them, reads them for the product and reads them again for the gated sum. Each trip is one of memory, and the kernels between them do few operations. Competing explanation: the time is that of the matrix units and of the decode, so fewer trips change little |
| Prediction | The sum inside the products up, together with streams stored once a block, saves 100 ms or more of the 379 at 4,000 tokens. One decode for 64 rows in the product down saves up to 30 more. Both are estimates |
| Control | `Forms::BEST` in the same program, before and after |
| Inputs | The first tokens of one long text, each absent expert read as in a usual prompt |
| Invariants | `mixonce`, `mixslices`, `mixalone`, the tiles and the kept operand keep every bit of `mixes`. All stay within the limit of `tests/prompt.rs` |
| Falsifier | The joined forms save less than two equal arms differ, or the time moves from the stage of the mixes into the next |
| Measurement | `plain_step MODEL prompt` with `best`, `+mixes` and the arms `mixes-…`, by whole prompts. The `stages` arms show where the time went |
| Arms | `mixes`: the products of a mix decode once for up to 64 rows, and the second gives the gated mean itself. `mixonce`: the streams are stored once a block, and the norms add what waits. `mixslices`: the norm of some rows runs beside the products of the rows before. `mixnormed`: the second mix gates the rounded rows. `mixalone`: a SIMD group norms one stream, without a barrier. Then other tiles and slices, and the product down over weights in threadgroup memory |
| Decision | A form joins `Forms::BEST` if whole prompts of both lengths are faster with it. `mixnormed` rounds in one more place, so it also needs the fidelity gate |

## Evidence

- [The kernel](../../modules/apple-m5-pro/qwen4/compute/src/prompt/staged.metal) with `MIX` 1 and 2, and [what each form does](../../modules/apple-m5-pro/qwen4/prompt-pass.md#the-mixes)
- `streams_stored_once_change_no_bit` and `a_prompt_leaves_what_plain_steps_leave` in [the tests](../../modules/apple-m5-pro/qwen4/compute/tests/prompt.rs)
- [The times](../../benchmarks/results/qwen4-prompt/README.md#the-mixes-over-staged-weights). The forms that lost are in `5d11f61b`: `mixes.metal`, `mixslices`, `mixnormed` and `mixalone`

Milliseconds of the stages of a prompt of 4,000 tokens:

| | First version | Joined, in registers | Both products staged |
| --- | ---: | ---: | ---: |
| Norm | 97 | 88 | 88 |
| Product down, with the low rows | 108 | 102 | 73 |
| Product up, with the gated streams | 176 | 102 | 81 |
| All | 381 | 292 | **243** |

**The mixes take 36% less time, and not half.** The norm moves about 25 GB at 4,000 tokens (arithmetic), so it already runs near the rate of the memory, and only fewer bytes can make it faster.

## History

- 2026-12-25 · Opened with the forms written and no time measured.
- 2026-12-25 · Added the product down over weights in threadgroup memory. Alone on the Mac mini, 8 such matrices by 2,048 rows took 4.37 ms with it against 5.14 with registers. The product up did not gain (5.52 against 5.36), so it keeps the registers.
- 2026-12-25 · First whole prompts of 4,000 tokens, two visits: 2,552 ms for the control, 2,492 with `mixes`, 2,483 with `mixonce` too. Slices of 256 rows lost 436 ms. With them, the staged product down took about 300 ms less than the registers.
- 2026-12-25 · `mixalone` chose another token in that run. It added the squares of a stream in another order. It now adds in the order of the usual norm, and a test compares the bits.
- 2026-12-25 · Whole prompts of 4,000 tokens, two visits: 2,150 ms without `mixes`, 2,051 with `mixes` and `mixonce`, which became the default. `mixalone` with its bits repaired took 2,052, slices of 1,024 rows 2,084, and the registers 2,062 against 2,051 of the staged product down. The stages at 4,000 tokens, one visit: norm 89 ms, down 103, up 103.
- 2026-12-25 · New hypothesis. The norm waits for memory (about 25 GB at 4,000 tokens, by arithmetic) and the products for the units, so they could share the time. Slices alone do not do that, because the groups of the first dispatch start before those of the next. With `Mixes::piece` the norm and the products take turns in small dispatches. Prediction, an estimate: 20 to 60 ms less at 4,000 tokens. It is false if the arms `mixes-turns-…` do not beat `mixes-usual`.
- 2026-12-25 · At `4a4eec6b`, 4,000 tokens, two visits: 2,150 ms without the forms, 2,062 with `mixes` and `mixonce`, 2,051 with the staged product down too, 2,052 with `mixalone`, and 2,084 with slices of 1,024 rows. `mixalone` now chooses the usual token. `mixnormed` gave 1,911 against 1,902 in a run with all the other forms.
- 2026-12-25 · `mixes` and `mixonce` are the default. The staged product down is off: its 0.5% at 4,000 tokens is within the noise, and at 32,000 both take 15.75 s. The fidelity gate gives the same report with and without it.
- 2026-12-25 · The staged product became faster by gathering its outputs in threadgroup memory ([QWEN4-74](qwen4-74.md)). Alone, 8 matrices by 2,048 rows: down 3.7 ms against 5.1 with registers, up 3.2 against 5.5. So the product up has a staged form too, `Mixes::staged_up`, which gates the gathered sums and adds the streams. Prediction, an estimate from those times: 60 ms less at 4,000 tokens with both.
- 2026-12-25 · At `5d11f61b`, four visits at 4,000 tokens: both products staged took 1,668 ms against 1,722, and won in every visit. Eight more visits gave 1,639 against 1,692, and 32,000 tokens 13,660 against 14,084. The prediction of 60 ms held nearly, with 53.
- 2026-12-25 · Taking turns lost: between 11 ms more and 16 less than the control with staged products, always behind the same products without turns, and 177 more with registers. More dispatches and barriers cost more than the overlap gives.
- 2026-12-25 · Both products staged is the default. The forms that lost left the code.
- 2026-12-25 · On the Mac mini, `42195079` against the default of `5d11f61b`, whose products are in registers, over the four reference texts of the gate: no value of 4,268 rows in the five captured blocks and after the last one differs in any bit, and none of 4,096 rows of scores. So the gate gives the same report, byte for byte: 95.34% and 96.12%.
- 2026-12-25 · New form, `mixinject`. The first product computed 260 outputs, and the last four, the weights of the streams, took a whole tile of 32. Now the norm computes those four in FP32 from the values that it holds, and the product has 256 outputs over held weights. At `e35dcb45` with the fan at its maximum, 4,000 tokens, two accepted processes of 12 visits: 8.4 and 7.7 ms less of 1,465, against 0.8 and 0.5 between equal arms. The product takes 62.8 ms in place of 72.9, and the norm 89.5 in place of 88.0. Fidelity passes with 95.58% of first choices and 96.18% of odds.
- 2026-12-25 · It stays off. After the 4,000 tokens the first token keeps its place, but its lead over the second goes from 1.75 to 5.99, in every visit. The texts of the gate have about 1,070 tokens and cannot tell rounding from a fault.
- 2026-12-26 · **The changed odds are rounding.** At `8142fbda`, the rows after 2,000, 3,000 and 4,000 tokens are as far from those of plain steps with `mixinject` as without it: 5,112,477 against 5,103,860, 5,654,257 against 5,672,440, and 3,810,126 against 3,833,672, in the sum that `plain_step compare` prints. After 4,000 tokens the first token leads by 5.07 with plain steps, 5.08 with `mixinject` and 6.10 with the default in that run. The distance grows evenly over the blocks. The older mixes, which also only round differently, give a lead of 5.61 at a place where the default gives 1.75.
- 2026-12-26 · Whole prompts at `cb104b04` with the fan at its maximum, High Power, two accepted processes of 8 visits. Without `mixinject`, 4,000 tokens take 8.60 and 8.25 ms more of 1,456, in all 16 visits, and 1,025 tokens 1.80 and 2.30 more of 400, in 15 of 16. At 129, 257 and 449 tokens it cannot be told from an equal arm, which differs by up to 2.8 ms there.
- 2026-12-26 · `mixinject` is the default at every length: it gains from 1,025 tokens on, and no loss shows below.

## Next step

A norm that moves fewer bytes, such as streams kept in another format, would change numerical conditions, so it needs a decision of the maintainer first.
