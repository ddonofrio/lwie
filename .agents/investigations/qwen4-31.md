# QWEN4-31 · Do LWIE's dense products reach Splash's bandwidth from 1 to 16 rows?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels · **Opened.** 2026-12-24

## Reason

[Issue #79](https://github.com/ddonofrio/lwie/issues/79), from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). A pass reads its dense matrices once for all its rows. At one row they are 1.64 GB of the 2.61 GB that it reads.

## Explanation

| Field | Record |
| --- | --- |
| Observation | At one row Splash multiplies 1.54 GB of projections in 5.5 ms and the head's 0.42 GB in 1.41 ms, 90% and 96% of the stated 307 GB/s ([pull request #72](https://github.com/ddonofrio/lwie/pull/72)) |
| Mechanism | At one row the memory is the limit, so what counts is that every core always has a read in flight: outputs side by side in consecutive bytes, and few threads for each output. From some number of rows the arithmetic is the limit, and the matrix units have more of it. Competing explanation: the waits between many small dispatches decide, and the kernel hardly matters |
| Prediction | One row: at most 5.5 ms for the projections and 1.41 ms for the head. The matrix units win from 3 or 4 rows on large matrices. Matrices of few outputs need lanes that share an output, because one threadgroup for each 32 outputs leaves cores without work |
| Limit of the gain | Reading the same bytes at 307 GB/s takes 5.0 and 1.36 ms. The arm that only reads gives the limit of this Mac |
| Control | Splash's figures at `4250b866`. Inside a run, the first arm repeated |
| Inputs | The weights of the real file. Rows of the real model for the check, and random rows for the timing |
| Invariants | A matrix keeps the bytes of the file. The largest error is within 1e-5 of the root mean square for rows in f32. For rows rounded to BF16 the root mean square of the error is within 5e-3, as issue #52 measured it, and the largest within ten times that |
| Falsifier | More than 5.5 ms for the projections or 1.41 ms for the head with every choice of the screen |
| Measurement | GPU time of one command over all matrices of a shape, free and with a wait between each two. A read of 64 MB before each command clears the caches. A visit is one unmeasured command and the median of three. Every arm runs in every round, in mirrored orders |
| Decision | A choice becomes the default of a shape and a number of rows where its median is best in the screen and a second run repeats it. A difference counts if its median exceeds five times the median of the repeated arm's and all rounds agree in its sign |

The choices under test:

| Choice | Alternatives |
| --- | --- |
| Order of a matrix | That of the file, or 32 outputs side by side. Q5_K and Q6_K only the second, since their blocks of 176 and 210 bytes split their codes in ways that a lane cannot read together |
| Unit | Lanes with f32 sums, or the matrix units with rows in BF16 and weights in FP16 |
| Threads | 4 or 8 SIMD groups, and 1 to 64 parts of the inputs for each output |
| Parts | Consecutive inputs, or every n-th run of 64 |
| Rows | In f32, in BF16, or in BF16 and read by the matrix units themselves |

## Evidence

- Code: [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/dense_product.metal), [their Rust side](../../modules/apple-m5-pro/qwen4/compute/src/dense_product.rs) and [the arranged order](../../modules/apple-m5-pro/qwen4/compute/src/dense_product/arrange.rs)
- Tests: [the order and the products](../../modules/apple-m5-pro/qwen4/compute/tests/dense_product.rs), and [the check on rows of the real model](../../modules/apple-m5-pro/qwen4/compute/examples/stage_check/checks/dense_product.rs)
- [The timing program](../../modules/apple-m5-pro/qwen4/compute/examples/dense_time/run.rs)
- **Missing.** Every check and measurement on the Mac mini.

## History

- 2026-12-24 · Opened with the kernels, their tests and the protocol. The kernel source ran as C++ on a CPU, with coroutines for the lanes, and matched the scalar decoders in all 1,536 cases. With matrices in the order of the file the same comparison fails. No device has run it.
- 2026-12-24 · The review of the code found that a row's values depend on the rows of its pass, now stated in the report. The crossover to the matrix units has to come from the timing of each shape.
- 2026-12-24 · First run on the M5 Pro, at 67dd385. The tests pass. On the real model `dense`, `dense-registers` and `dense-matrix` fail 2, 3 and 7 of 140 rows by their largest error alone, in registers and matrix units alike, while every mean error is within its limit. The error was divided by the size of all the rows of a pass together. The check now divides each row by its own size, with the same limits, which tells large rows from a fault of the kernel.

## Next step

The check on the real model, then the screen, then the timing of the chosen kernels.
