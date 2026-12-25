# QWEN4-78 · Can the mixes of a Qwen4 prompt take half their time?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, prompts of 4,000 and 32,000 tokens · **Opened.** 2026-12-25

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

- [The kernels](../../modules/apple-m5-pro/qwen4/compute/src/prompt/mixes.metal) and [what each form does](../../modules/apple-m5-pro/qwen4/prompt-pass.md#the-mixes)
- `mixes_in_slices_change_no_bit` and `a_prompt_leaves_what_plain_steps_leave` in [the tests](../../modules/apple-m5-pro/qwen4/compute/tests/prompt.rs), in a Linux emulator so far

## History

- 2026-12-25 · Opened with the forms written and no time measured.
- 2026-12-25 · Added the product down over weights in threadgroup memory. Alone on the Mac mini, 8 such matrices by 2,048 rows took 4.37 ms with it against 5.14 with registers. The product up did not gain (5.52 against 5.36), so it keeps the registers.
- 2026-12-25 · First whole prompts of 4,000 tokens, two visits: 2,552 ms for the control, 2,492 with `mixes`, 2,483 with `mixonce` too. Slices of 256 rows lost 436 ms. With them, the staged product down took about 300 ms less than the registers.
- 2026-12-25 · `mixalone` chose another token in that run. It added the squares of a stream in another order. It now adds in the order of the usual norm, and a test compares the bits.
- 2026-12-25 · Whole prompts of 4,000 tokens, two visits: 2,150 ms without `mixes`, 2,051 with `mixes` and `mixonce`, which became the default. `mixalone` with its bits repaired took 2,052, slices of 1,024 rows 2,084, and the registers 2,062 against 2,051 of the staged product down. The stages at 4,000 tokens, one visit: norm 89 ms, down 103, up 103.
- 2026-12-25 · New hypothesis. The norm waits for memory (about 25 GB at 4,000 tokens, by arithmetic) and the products for the units, so they could share the time. Slices alone do not do that, because the groups of the first dispatch start before those of the next. With `Mixes::piece` the norm and the products take turns in small dispatches. Prediction, an estimate: 20 to 60 ms less at 4,000 tokens. It is false if the arms `mixes-turns-…` do not beat `mixes-usual`.

## Next step

Time the arms on the Mac mini.
