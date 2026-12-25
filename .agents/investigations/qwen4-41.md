# QWEN4-41 · Run the DFlash2 draft on the device

**Status.** Open · **Stage.** Prototype · **Scope.** DFlash2 for Qwen4-35B-A3B (incoai's and RadixArk's folders) on Apple M5 Pro, eight rows, one sequence · **Opened.** 2026-12-24

## Reason

[Issue #89](https://github.com/ddonofrio/lwie/issues/89) builds the draft of the first Qwen4 version. It has to give the candidates of the [scalar form](../../benchmarks/dflash.py), and its time counts in every cycle.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash's draft takes 1.77 ms with each of its 91 dispatches alone ([issue #89](https://github.com/ddonofrio/lwie/issues/89), from the profile of [issue #44](https://github.com/ddonofrio/lwie/issues/44)). A run reads 315 MB with the reduced head, computed from tensor sizes |
| Mechanism | At the 307 GB/s that Apple states, 315 MB take at least 1.03 ms. The rest is arithmetic, waiting between dispatches and reads below that rate. Fewer dispatches and 4-bit products on the matrix units reduce it. Competing explanation: the head decides the time, and the other kernels hardly matter |
| Prediction | The chained run takes less than 1.77 ms on the device |
| Limit of the gain | 0.74 ms for each run, if a run reached the stated bandwidth |
| Control | The scalar form for the guesses. Splash's figure for the time, which another program measured in another way, so only a clear difference counts |
| Inputs | The recorded texts and target rows of [issue #43](https://github.com/ddonofrio/lwie/issues/43), and both draft folders |
| Invariants | The 16 candidates of every start and level are those of the scalar form, and the odds share at least 99% |
| Falsifier | Other candidates, or a run that takes 1.77 ms or more |
| Measurement | `examples/draft`: the record of every start, the median of 101 runs of each arm in turns, each dispatch alone, the candidates that each arm shares with the default, and the footprint |
| Arms | The window in FP32 or FP16. 1, 2 or 4 SIMD groups for 32 outputs of a product, and 1, 2, 4 or 8 for the head. Steps of 64 or 32 inputs. With and without the second BF16 rows. The default twice, for the noise |
| Decision | The fastest arm that keeps the candidates becomes the default |

## Evidence

- [The design of the kernels](../../modules/apple-m5-pro/qwen4/draft.md)
- Code: [the folder, the weights and the run](../../modules/apple-m5-pro/qwen4/compute/src/draft/mod.rs), and [the program that records and times](../../modules/apple-m5-pro/qwen4/compute/examples/draft/main.rs)
- Tests: [the reader, the rounding and the sizes](../../modules/apple-m5-pro/qwen4/compute/tests/draft.rs), and [the run](../../modules/apple-m5-pro/qwen4/compute/tests/draft_run.rs)
- Raw logs, records and the two programs that look for the cause: `~/lwie-draft-results` on the Mac mini.
- **Missing.** The run inside a cycle of the engine, which [issue #90](https://github.com/ddonofrio/lwie/issues/90) measures.

## Results

All on the Mac mini (M5 Pro, 24 GB) on 2026-12-24, alone on the machine, with swap at 725.12 MB before and after. The record is of `32505c6`, the times are of `813cc54` without one arm that did not compile.

**The guesses miss their mark.** The record has 4,060 starts of four texts, 28,420 rows of guesses.

| Against `dflash.py` | incoai | RadixArk |
| --- | ---: | ---: |
| Rows with the same 16 candidates | 99.51% | 99.44% |
| Starts with the same candidates in all seven rows | 96.65% | 96.23% |
| Rows with the same first candidate | 99.96% | 99.96% |
| Odds shared, mean | 99.97% | 99.96% |
| Odds shared, percentile 1 | 99.94% | 99.94% |
| Odds shared, least | 39.1% | 0.3% |
| Rows that share less than 99% | 38 | 56 |

The ticket asks for the same 16 candidates at every start and 99% of the odds. 138 rows of incoai's draft and 158 of RadixArk's have other candidates, and each has exactly one that differs. The rows that share less than 99% are all among them. A candidate that both have differs by at most 0.0047 in its score.

**The cause is the FP16 of the head's weights.** The matrix units take the head's six-bit codes times their scales as FP16, which rounds a weight by up to one part in 2,048. The [dense products](../../modules/apple-m5-pro/qwen4/dense-products.md) round the same way for the target. `dflash.py` was run with each rounding of the kernels alone, against the device's record of incoai's draft:

| Form of `dflash.py` | Rows with other candidates than the device | Difference of a score, median and largest |
| --- | ---: | ---: |
| As it is | 138 | 0.0016, 0.0047 |
| Head in FP16 | 5 | 0.00008, 0.0005 |
| Rows as two BF16 numbers | 138 | 0.0016, 0.0046 |
| Both | 5 | 0.00009, 0.0006 |

Its own rounding is no cause: in FP64 it gives the same candidates as in FP32 on all rows of the first text. FP64 ran on that text only, because it takes four minutes for each. The five rows are near ties too. With the present kernels, at `70744d2f`, `dflash.py` gave both scores of the two candidates that change places in every differing row, 138 of incoai's draft and 162 of RadixArk's:

- The FP16 head alone turns 132 and 160 of them. In the other eight it leaves the two at most 0.00006 apart, less than the 0.00008 of the remaining roundings.
- In 299 of the 300 the two were apart by at most twice the largest difference of a common candidate of that row. The other one, start 289 of the fourth text, was 0.0029 apart with a limit of 0.0021, and the FP16 head turns it.
- Two records of incoai's draft are equal byte for byte.

**It costs no guess on these texts.** [`drafts.py`](../../benchmarks/drafts.py) scored the records against the target's own, with the draft's odds cut at 0.9:

| Record | Sampled: chain, 16-row tree | Temperature 0: chain, 8-row tree |
| --- | ---: | ---: |
| `dflash.py` | 2.6273, 2.9242 tokens a pass | 2.3548, 2.5612 |
| The device | 2.6274, 2.9244 | 2.3548, 2.5612 |
| `dflash.py`, RadixArk's draft | 2.5753, 2.9218 | 2.3470, 2.5359 |
| The device, RadixArk's draft | 2.5753, 2.9217 | 2.3484, 2.5375 |

So the kernels stay as they are. Exact weights would need a second product for each step of the head.

**The maintainer changed the check on 2026-12-25.** A draft now has to keep the same tokens a pass as `dflash.py`, within 0.1%, in place of the same 16 candidates at every start. The target tests every guess, so a candidate decides nothing about the text. With the exact window both drafts pass: the largest difference is +0.06%, of RadixArk's chain at temperature 0. [QWEN4-72](qwen4-72.md#results) has the figures of the default window. Two more conditions tell a wrong kernel from a rounding one, and the exact window is held to them: at least 99.9% of the odds shared on average, and a named cause for every row with another candidate.


**A run takes 1.975 ms**, after two choices of the kernels that the first form lacked. Medians of 101 runs in turns, in two programs:

| Arm | GPU ms | Rows with the candidates of the first form, of 1,407 |
| --- | ---: | ---: |
| First form: two SIMD groups for 32 outputs, steps of 64 inputs | 2.289, 2.287 | |
| The same again | 2.287, 2.292 | 1,407 |
| **Four groups, steps of 32: the default now** | **1.975, 1.975** | **1,407** |
| Four groups | 2.048, 2.049 | 1,406 |
| Steps of 32 | 2.066, 2.061 | 1,406 |
| One group | 2.916, 2.914 | 1,407 |
| Head with 1, 2 or 8 groups in place of 4 | 2.301, 2.292, 2.342 | 1,407 |
| Window in FP16 | 2.290, 2.289 | 1,403 |
| Without the second BF16 rows | 2.285, 2.289 | 1,277 |

- The new default ran over all 4,060 starts too. Its candidates agree with `dflash.py` in the same share of rows as those of the first form, and with the first form in 99.97% of them.
- Eight groups do not fit in the memory of a threadgroup, and the compiler refuses a tensor of 4-bit codes with 16 inputs.
- FP16 for the window saves 10.5 MB and no time. FP32 stays.
- The second BF16 rows cost no time, and without them 130 rows have other candidates.
- The first form took 2.27 to 2.29 ms with the reduced head, 2.65 with 148,288 rows of it and 3.36 with all. One to sixteen rows that join the window take the same time.
- Its dispatches alone sum to 2.18 and 2.27 ms, as much as the run, so waiting between them costs little. The head takes 0.70 of it, the attention 0.36 to 0.45, `gate` and `up` 0.25, `down` 0.23 and the convolution weights 0.17. The head alone in a command pays no visible extra, unlike the target's.

**The prediction failed.** It asked for less than Splash's 1.77 ms, which is the sum of dispatches alone in another program. Bytes read, computed: 315 MB, so 1.03 ms at least at 307 GB/s.

**Memory.** The draft holds 439,386,112 bytes of the device, against 439,367,424 planned. The process grows by 574.6 MB with the first run. That includes the pages that the reading of the folder touched.

## History

- 2026-12-24 · Opened before any run on a device. The kernels ran on Linux as C++ with stand-ins for Metal, on a random draft of two layers with the real dimensions, against the scalar form. This checks the formulas and no property of the device. Of 35 rows of guesses near and past the end of the window, all had the same 16 candidates with the window in FP32, and 32 with the window in FP16. Without the second BF16 rows, 8 of 21 rows of another set had the same candidates. FP32 is the default until the device says what it costs.
- 2026-12-24 · The head kernel now reads the order of the dense products, still before any run on a device. In the same emulation all 35 rows of guesses kept their candidates and their scores.
- 2026-12-24 · The review of the kernels asked for a device test against the scalar form. It has one layer and 2,090 rows, past the end of the window, and passes in the emulation.

- 2026-12-24 · First runs on the Mac mini. All five device tests pass. The guesses miss the mark of the same candidates, the cause is named, and the prediction of the time failed. The two arms that won were joined, won again and became the default.

- 2026-12-25 · The maintainer accepted the check by tokens a pass.

## Next step

Measure the draft inside a cycle ([issue #90](https://github.com/ddonofrio/lwie/issues/90)), then the short list of candidates for its head ([issue #141](https://github.com/ddonofrio/lwie/issues/141)), which is the largest single part.
