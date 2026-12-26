# QWEN4-31 · Do LWIE's dense products reach Splash's bandwidth from 1 to 16 rows?

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, isolated kernels · **Opened.** 2026-12-24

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
| Invariants | A matrix keeps the bytes of the file. The largest error is within 1e-5 of the root mean square for rows in f32. For rows rounded to BF16 the root mean square of the error is within 5e-3, as issue #52 measured it, and each error within 2^-8 + 2^-11 of the sum of the sizes of its terms. That bound replaced one of ten times the limit, which had no reason behind it, after the first run |
| Falsifier | More than 5.5 ms for the projections or 1.41 ms for the head with every choice of the screen |
| Measurement | GPU time of one command over all matrices of a shape, free and with a wait between each two. A read of 64 MB before each command clears the caches. A visit is one unmeasured command and the median of three. Every arm runs in every round, in mirrored orders |
| Decision | A choice becomes the default of a shape and a number of rows where its median is best in the screen and a second run repeats it. A difference counts if its median exceeds five times the median of the repeated arm's and all rounds agree in its sign |

The choices under test:

| Choice | Alternatives |
| --- | --- |
| Order of a matrix | That of the file, or 32 outputs side by side. Q5_K and Q6_K only the second, since their blocks of 176 and 210 bytes split their codes in ways that a lane cannot read together |
| Unit | Lanes with f32 sums, or the matrix units with rows in BF16 and weights in FP16 |
| Threads | 4 or 8 SIMD groups, also 16 or 32 for matrices of up to 2,048 outputs, and 1 to 64 parts of the inputs for each output |
| Parts | Consecutive inputs, or every n-th run of 64 |
| Rows | In f32, in BF16, or in BF16 and read by the matrix units themselves |
| Loads of a lane | Four codes at a time, a run of 64 at once, the next run during this one, or four at a time with the rows in threadgroup memory |

## Evidence

- Code: [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/dense_product.metal), [their Rust side](../../modules/apple-m5-pro/qwen4/compute/src/dense_product.rs) and [the arranged order](../../modules/apple-m5-pro/qwen4/compute/src/dense_product/arrange.rs)
- Tests: [the order and the products](../../modules/apple-m5-pro/qwen4/compute/tests/dense_product.rs), and [the check on rows of the real model](../../modules/apple-m5-pro/qwen4/compute/examples/stage_check/checks/dense_product.rs)
- [The timing program](../../modules/apple-m5-pro/qwen4/compute/examples/dense_time/run.rs)
- Results: [the tables of the report](../../modules/apple-m5-pro/qwen4/dense-products.md#times) and [the fastest arm of every kind](../../modules/apple-m5-pro/qwen4/dense-products-screen.md). The full output is on the Mac mini, in `~/lwie-dense-products-results`: `screen`, `screen2`, `chain` to `chain5`, `time-old`, `time-new`, `time-new2`, `time-final` and `head` to `head7`

## Result

At ecb5e26 the projections take 5.16 ms at one row when they run at once, against the 5.5 of the target, and 6.53 when each waits for the one before. The head takes 1.60 ms alone and adds 1.40 ms to the projections, against 1.41. So the kernels reach Splash's rate. The head alone misses the target by a cost that its command pays once, whose cause is unknown.

What the prediction got wrong:

- **Large groups matter more than parts.** In a chain, groups of 16 or 32 SIMD groups make matrices of up to 512 outputs 6% to 40% faster at 8 and 16 rows than the best smaller group. The first choices lacked them, and the projections at 16 rows fell from 16.57 to 10.41 ms in a chain and from 11.36 to 7.82 at once.
- **The crossover differs by matrix**, from two rows for Q8_0 4,096 to 2,048 to between five and eight for Q5_K.

Arms that lost or gained little, each against the best of the same shape and rows:

| Arm | Outcome |
| --- | --- |
| Next run loaded during this one | Q5_K at one row 3% faster, the head at two rows about 1%. In use there. No gain for the other shapes |
| Run of 64 at once | Q6_K 256 to 8,192 at two rows 2% faster, in two runs. In use there |
| Rows in threadgroup memory | Q8_0 at two rows 2% faster for 512 to 2,048 and 2,048 to 8,192, and faster for 256 to 8,192. In use there. For the head level at one row and up to 0.18 ms slower at two |
| Fewer operations to decode Q5_K and Q6_K, by centring the codes as integers | Level at one row, 2% to 5% slower for the head at two and 9% for Q6_K 256 to 8,192. Removed |
| Rows stored in BF16 | Faster at 4 to 16 rows in the free screen, 0.4 to 0.9 ms over all products of a pass. At 16 rows best when the matrix units read them from memory. The kernels before would have to write BF16, so it is not in the interface yet |
| Matrices in the order of the file | Slower almost everywhere. Q8_0 4,096 to 2,048 is 2% to 7% faster so in the matrix units, free, from two rows |
| The head as 256, 512 or 1,024 inputs, in pieces, in groups of 16 and 32, or its bytes read as Q8_0, Q5_K or BF16 | All 1.60 to 1.64 ms at one row. This ruled out shape, group and format, and left the cost for each command |


## History

- 2026-12-24 · Opened with the kernels, their tests and the protocol. The kernel source ran as C++ on a CPU, with coroutines for the lanes, and matched the scalar decoders in all 1,536 cases. With matrices in the order of the file the same comparison fails. No device has run it.
- 2026-12-24 · The review of the code found that a row's values depend on the rows of its pass, now stated in the report. The crossover to the matrix units has to come from the timing of each shape.
- 2026-12-24 · First run on the M5 Pro, at 67dd385. The tests pass. On the real model `dense`, `dense-registers` and `dense-matrix` fail 2, 3 and 7 of 140 rows by their largest error alone, in registers and matrix units alike, while every mean error is within its limit. The error was divided by the size of all the rows of a pass together. The check now divides each row by its own size, with the same limits, which tells large rows from a fault of the kernel.

- 2026-12-24 · The largest errors were values whose terms cancel. In one of them the f32 reference was further from an f64 sum than the kernel. The check now compares with f64 sums and bounds each rounded value by the sizes of its own terms. All 140 comparisons pass for the choices of the module, for lanes and for matrix units, and all 140 fail for matrices in the order of the file.
- 2026-12-24 · Screened free and in a chain, then chosen from the chain, since most products of a pass wait. Q8_0 2,048 to 8,192 is the exception: its best kernel in a chain was 20% slower at once with others, so it takes one that loses up to 5% in a chain. `dense` and the tests pass again with the final choices.
- 2026-12-24 · Two threads timed the head behind other work. The kernel chosen alone for 8 and 16 rows is 0.35 to 0.5 ms slower there, so the choice is now the one that is fast behind a wait. The [table](../../modules/apple-m5-pro/qwen4/dense-products.md#the-head) has every arm.

## Next step

Time the products inside the engine's own pass (issues #80 and #87). Two questions stay open: why the head alone pays 0.22 ms, and what remains of the gain of rows stored in BF16 once the kernels before write them so.
