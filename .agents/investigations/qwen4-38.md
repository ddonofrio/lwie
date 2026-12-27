# QWEN4-38 · Do the head, the best 20 and the sampler fit in the time Splash's head takes?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, `output.weight` with 1 to 16 rows, isolated · **Opened.** 2026-12-24

## Reason

[Issue #86](https://github.com/ddonofrio/lwie/issues/86) asks for the last step of a pass: the scores of 248,320 tokens, the best 20 of each row and the draw, from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54).

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash's head product takes 1.41 ms in a plain step (PR #72). Reading its 417 MB takes at least 1.36 ms at 307 GB/s |
| Mechanism | One product for all rows, then a selection that reads each score once and afterwards only 32 numbers for each part it keeps. Competing explanation for a slow result: at 16 rows the scores take 15.9 MB, and reading them back costs more than the choice |
| Prediction | The selection adds less than 0.05 ms at one row and less than 0.15 ms at 16. The sampler takes less than 0.02 ms for 16 rows |
| Limit of the gain | The product is bound by its bytes. The selection could at most cost nothing |
| Control | The product alone, in registers and in the matrix units, and a read of the same bytes |
| Inputs | The first file of the model. Rows of random values for the timing, whose work does not depend on them, and rows of the scalar reference for the check |
| Invariants | The selection equals a full sort of the same scores. The product keeps the limits of [QWEN4-31](qwen4-31.md) |
| Falsifier | The selection takes more than a tenth of the product at any number of rows |
| Measurement | GPU time that an arm adds to a command which first reads 64 MB to clear the caches. [QWEN4-31](qwen4-31.md) found that a head alone in its command takes 0.2 ms more. A visit is one unmeasured command and the median of three. Every arm runs in every round, in mirrored orders, 24 rounds |
| Decision | The head becomes the engine's if the check passes. From three rows the product takes registers in place of the matrix units unless those save more than five times the noise. If they do, the overlap of the odds in both forms decides with the time, and both are recorded. The division of the first kernel takes the fastest of the three arms if its gain exceeds five times the noise of the repeated arm |

If the read of the scores is a visible part of the time, the next arm writes the best score of each block from the product itself, where the 32 outputs of a tile are already in one SIMD group. That removes the first kernel and its wait. It changes the source of issue #79, so it waits for a measurement that asks for it.

## Evidence

- Code: [the selection](../../modules/apple-m5-pro/qwen4/compute/src/output/select.metal), [its Rust side](../../modules/apple-m5-pro/qwen4/compute/src/output.rs) and [the sampler](../../modules/apple-m5-pro/qwen4/compute/src/output/sampler.rs)
- Tests: [the selection and the sampler](../../modules/apple-m5-pro/qwen4/compute/tests/output.rs), and [the check on rows of the real model](../../modules/apple-m5-pro/qwen4/compute/examples/stage_check/checks/output.rs)
- [The timing program](../../modules/apple-m5-pro/qwen4/compute/examples/head_time/run.rs)
- Raw output on the Mac mini, in `~/lwie-head-results`: `output`, `output-registers`, `output-unprepared`, `head`, `head-2`, `screen` and `screen-2`, and with the last kernel `output-final`, `output-registers-final`, `output-unprepared-final`, `head-final` and `head-final-2`
- **Missing.** Rows of more than one prompt.

## Open form for top_k 0 and above 128

[Issue #147](https://github.com/ddonofrio/lwie/issues/147), 2026-12-25. Until now such a request was refused.

- **Mechanism.** The best 128 of a row nearly always hold all that top_p 0.95 keeps, and the sum of all the weights proves it. The device can add that sum in one more pass over the scores.
- **Prediction.** The third kernel adds less than 0.1 ms at one row and less than 0.2 at 16, and fewer than 1 in 50 rows of the four measured prompts need the host.
- **Falsifier.** More rows need the host, or a request with top_k 20 takes longer than before.
- **Control.** `Arm::Select(128)` for the kernel. A full sort of the same scores for the odds.
- **State.** The odds equal a full sort in tests over 1,125 settings, and the kernel stays within 1e-4 of a sum in doubles, in the Linux emulator. Nothing has run on the M5 Pro.

## Result

At d3a0574, on macOS 27.2.1 with swap level, the checks pass and [the times](../../modules/apple-m5-pro/qwen4/head.md#times) repeat within 0.01 ms.

- **The predictions hold.** The selection adds 0.037 ms at one row and 0.088 at 16, at most 3.7% of the product. The sampler takes 2.6 µs for 16 rows.
- **The matrix units stay from three rows.** They save 0.18, 1.4 and 6.1 ms at 4, 8 and 16 rows, and the noise is at most 0.006. They keep an overlap of 0.9992 with the scalar odds, against 1.0000 in registers.
- **The division of the first kernel does not matter.** 2, 4 and 8 SIMD groups are level, so it keeps 4.
- **The slow path takes 15 ms a row.**
- **Not predicted.** At 8 and 16 rows the product takes 2.27 and 2.38 ms after other work, against 1.90 and 2.01 alone in its command ([QWEN4-31](qwen4-31.md)). At one and two rows it is the other way round. Its kernels were chosen alone.
- **Another kernel removes that loss.** After a read, 4 SIMD groups with 4 parts take 1.77 to 1.78 ms at 8 rows and 1.91 to 1.92 at 16, against 2.28 and 2.36 to 2.37 for the choice of the first run. Both runs and all rounds agree in the sign, and the repeated arm differs by at most 0.008 ms. In some rounds the gain is only 0.04 to 0.08 ms, so the kernel has two states whose cause is unknown. 8 SIMD groups with 8 spread parts take 1.79 to 1.80 and 2.02 ms, and are the only choice that is also fast [behind the real projections](../../modules/apple-m5-pro/qwen4/dense-products.md#the-head), so the head takes them at 8 and 16 rows.

The arm that writes the best score of each block from the product could save at most the first kernel, 0.012 ms at one row and 0.063 at 16.

At e5f3fa1, with that kernel, the checks give the same errors, the same 33 changed places and the same overlap. The scores and the best 20 take 1.43, 1.43, 1.72, 1.85 and 2.10 ms at 1, 2, 4, 8 and 16 rows.

## Result for up to 128 tokens

At d0f0cc4, on macOS 27.2.1 with swap level, the 7 tests of `metal` and the 9 of `output` pass on the M5 Pro, the selection against a full sort among them. Two runs of `head_time` agree within 0.001 ms.

- **The predictions hold.** The best 128 take 0.143 ms at one row, under the 0.2 predicted, and 0.194 at 16, under 0.25.
- **The best 20 keep their time.** They take 0.037 to 0.038 ms at one row and 0.089 at 16, against 0.036 and 0.088 before. The limit was 0.006 ms, so one source serves all sizes.
- **The second turn costs little.** 65 tokens take 0.006 to 0.007 ms more than 64.

The output is in `turn2-tests.txt`, `turn2-head-1.tsv` and `turn2-head-2.tsv` in `~/lwie-head-results` on the Mac mini.

## History

- 2026-12-24 · Opened with the kernels, the sampler and their tests. The source of the selection ran as C++ on a CPU, with coroutines for the lanes, and equalled a full sort for vocabularies of 40 to 1,048,576 tokens. No device has run it.
- 2026-12-24 · The review of PR 111 asked for the product in registers as an arm at every size of a pass, and for the two kernels of the selection apart. Both were added before the first run.
- 2026-12-24 · First run on the Mac mini, two timings and three checks.
- 2026-12-24 · Two screens of the matrix choices at 4, 8 and 16 rows, at 4d729b2.
- 2026-12-24 · Three checks and two timings with the new kernel, at e5f3fa1. The head becomes the engine's.

- 2026-12-24 · [Issue #126](https://github.com/ddonofrio/lwie/issues/126) extends the selection from 64 to 128 tokens, the most that the SDK accepts. Prediction, before any run on a device: less than 0.2 ms at one row and less than 0.25 at 16, and the best 20 stay within 0.006 ms of their time, because the compiler removes the turns from their kernel. If the best 20 get slower by more than five times the noise, the kernel for 128 becomes a source of its own. The device code ran on Linux in the emulator and equalled a full sort for 65, 96, 100 and 128 tokens.
- 2026-12-24 · Tested and timed on the Mac mini, with 65 tokens as one more arm. The kernel for up to 128 stays.

## Next step

The fidelity runs of the engine report the head once apart, with the same hidden rows through registers and through the matrix units, to split its error from the one that reaches it.
