# QWEN4-40 · What does a checked row cost in a pass of Qwen4?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro with 24 GiB, passes of 1 to 16 rows after about 1,000 tokens, without the draft · **Opened.** 2026-12-24

## Reason

[Issue #88](https://github.com/ddonofrio/lwie/issues/88), from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). The speculation loop buys rows by their cost, so it needs the line of LWIE's own pass.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash's cycle takes 18.10 + 0.86 ms for each row with its draft. Without it, copies of one token take 15.37, 17.24, 18.45, 20.00 and 23.84 ms at 1, 2, 4, 8 and 16 rows ([the profile](https://github.com/ddonofrio/lwie/pull/72)) |
| Mechanism | A pass reads the dense matrices and the head once for all rows. A further row adds its own experts, arithmetic, and the experts that are not in memory. Competing explanation: the wider kernels lose what the single read saves, or the reads from the SSD hide both |
| Prediction | With LWIE's store, a tree of 8 rows takes 17 to 20 ms and a further row 0.7 to 0.95 ms. The gain over Splash is in the start of the line and not in its slope, because the kernels of the experts alone go from 2.46 to 8.72 ms between 1 and 8 rows ([the expert pass](../../modules/apple-m5-pro/qwen4/expert-pass.md)) |
| Limit of the gain | The bytes of a pass at 307 GB/s: 8.5 ms at one row, 10.8 at 4 and 12.9 at 8 |
| Control | Plain steps of the same engine for the results. For the times, the first form repeated, and Splash's recorded times as a bearing |
| Inputs | The first text of [the frozen reference](../../benchmarks/results/qwen4-splash-baseline/reference.md), a code text. A pass of a tree holds the next three tokens of the text and beside them tokens that the model finds likely, as refused guesses. A pass of copies holds one token many times |
| Invariants | Each row equals the plain step of its own path within the limits of the kernels. A pass that keeps nothing leaves every bit as it was. Process memory below 20.03 GB and level swap |
| Falsifier | Neither count of the fidelity tool reaches its mark at one of the sizes 2, 4, 8 and 16 or in trees, or a pass of 8 rows takes 21.3 ms or more, Splash's 23.0 less the 1.77 of its draft |
| Measurement | 64 passes a visit after 8 that do not count, every size upward and then downward. The median of the time from the call to the result, distinct and missing experts, the time without a command, and the reads of n-gram rows |
| Decision | The line goes to the loop of [issue #90](https://github.com/ddonofrio/lwie/issues/90). The fastest form becomes the default if its gain is over five times the difference between the two equal arms. If the forms win at different sizes, each size takes its own |

The arms at 1, 2, 4, 8 and 16 rows:

| Arm | Question |
| --- | --- |
| Early start | Does it pay to run block 0 while the host fetches the n-gram rows and encodes? A tree with refused guesses can need over a hundred reads |
| Early start, then commands of 16, 8, 4, 2 or 1 blocks | Does the device stay busy while the host still encodes? |
| State written in every pass, and after 4 or 8 waiting rows | Which wait is best with the kept rows of real passes? [QWEN4-48](qwen4-48.md) asks it for the kernel alone |
| Host step | What does the wait inside the pass save when several rows miss experts? |

**Encoding ahead is replaced.** The design encodes the pass while the draft runs, before its rows are known. The early start hides the same time with less: the device begins with block 0 after the host has encoded that block alone. `encode` in the results shows whether more is left to save.

## Evidence

- Code: [the pass](../../modules/apple-m5-pro/qwen4/compute/src/engine/device.rs), [its rows](../../modules/apple-m5-pro/qwen4/compute/src/engine/pass.rs) and [the timing program](../../modules/apple-m5-pro/qwen4/compute/examples/verify_pass/time.rs)
- Tests: [passes against plain steps on a small made model](../../modules/apple-m5-pro/qwen4/compute/tests/verify.rs)
- Guide: [the verify pass](../../modules/apple-m5-pro/qwen4/verify-pass.md)
- Results: [times, forms and the first fidelity runs](../../benchmarks/results/qwen4-verify-pass/README.md)
- **Missing.** The stage that moves the choices between two sizes.

## Fidelity by size

The issue asks for every compiled size apart since 24 December 2026: all positions in chains of 2, 4, 8 and 16 rows, and once in trees of 8 rows with three kept and five refused. Each run is compared with Splash's reference and with the plain steps of the same engine. The second comparison tells how much the size of a pass moves the model. The size that a token gets in a generation depends on the clock, so a large difference here would make replies depend on it too.

## History

- 2026-12-24 · Opened with the pass, the commit of a kept path, their tests and the programs. The code type-checks for Apple silicon. No device has run it.
- 2026-12-24 · Added the scoring by size, the replay of recorded passes, and a test that loses a pass at each block with kept rows waiting. By reading, the second run applies them once: the tape drops them when it plans the write. The device has to confirm it.
- 2026-12-24 · Ran the device tests in an emulator on Linux. The chains failed at a limit of 1e-2 for two reasons, and neither is a fault. Two experts whose router scores are 6e-5 to 7e-3 apart swap. And passes of several rows round to BF16: noise of that size on every product of the reference makes the same tokens jump, with 1.2e-2 to 1.9e-2 over the rows of the head, against at most 1.6e-2 in the passes. The test now compares with the reference, accepts at most three swaps, and has a limit of 3e-2.
- 2026-12-24 · Equal bits hold for a path with and without other branches after it, and for a pass that is lost at any block. They do not hold between a chain and plain steps, also in registers. The recurrent step takes the rows before an output into its products, which differs in the last bits, and a BF16 rounding after it makes up to 7e-3 of a row from that.
- 2026-12-24 · First times and fidelity on the M5 Pro at `b8d6bac`. Rows of 8 pass the gate with 95.65% and 96.00%, and differ from one-row passes in 3.5% of the first choices. **The prediction on the time failed.** A tree of 8 rows takes 22.5 ms, and 22.25 with the early start, against 17 to 20 predicted and a goal below 21.3. Copies of one token take 1.8 to 3.0 ms less than Splash's, so the excess is in the experts of different rows. The third and the ninth row cost about 2.4 ms each. The early start won every pair and is the default. Smaller commands after it gained nothing.
- 2026-12-24 · On the device a longer chain first changed the last bits of the rows before it, also in registers: 1e-7 from block 2 on. Fast math orders the same sums differently in each compiled form, and two choices still followed the size of a pass: the kernels compiled for each number of rows, and inside the expert kernel the form for the rows of a tile. With `Settings::registers` both are now fixed, and every comparison of equal bits passes at `fc37c4b1`.
- 2026-12-24 · Timed the parts. From 1 to 8 rows the experts grow by 6.7 ms and everything else by 3.2. At the ninth row the parts outside the experts add 1.1 ms at once, which fits their kernels for 16 rows. [Issue #139](https://github.com/ddonofrio/lwie/issues/139) tries kernels for more sizes.
- 2026-12-24 · GitHub's Mac, a virtual device without the matrix units, passed every comparison with the reference, and failed the one of equal bits between chains of different lengths. That device takes another kernel for the last expert product, which still chose its form by the rows of a tile. `Settings::registers` now fixes it there too.
- 2026-12-25 · The limit of 3e-2 hid a missing part. An engine without the shared expert of a block passed the comparison: the small model's random weights had one scale, so that expert, the later mixers and the n-gram rows added less than 1% of a row, about the rounding of the kernels. The model now weighs them, and in the emulator the test notices each of 20 engines that lack the mixer, the router, the shared expert or one of the mixes of a block. The complete engine passes there with the new weights too.
- 2026-12-25 · `plain_step score --registers` computes single stages without the matrix units, to find which one moves 3.5% of the first choices between 8 rows and one. The control is every stage in registers at both sizes: what still differs then comes from the order of the recurrent sums alone, and says how much the model amplifies a change of the last bits.
- 2026-12-25 · With the model weighed, a near-tie of two experts changes the rows of later tokens too, through the recurrent state and the attention. The emulator showed it with the matrix units on: two experts 0.002 apart swapped at token 4, and tokens 5 to 15 differed. The comparison used to leave out only the token with the swap. It now runs the reference with the experts that the engine took, so every row counts. These have to be exactly the best eight of the engine's own router scores, and the scores of all experts are held to the limit of the rows, so a swap needs no limit of its own ([issue #120](https://github.com/ddonofrio/lwie/issues/120) brought this form).
- 2026-12-25 · Scored the other sizes and trees at `7a614541`. All pass: 95.58% to 95.92% of the first choices and 96.06% to 96.21% of the odds against Splash. Against the scalar reference all sizes agree in 96.3% to 97.0% of the first choices, so no size is clearly further from the model. Passes of 2 rows differ from those of one as much as passes of 16 do. The commit of the kept rows takes 0.2 ms.

- 2026-12-29 · [The program](../../benchmarks/results/qwen4-verify-pass/stages.sh) for the last question is written: passes of 1 and of 8 rows with the same stage in registers, for each stage, for all and for none. It also lists every position whose first choice differs, with both scores. It has not run.

## Next step

The stage that moves 3% of the choices between two sizes, with that program.
