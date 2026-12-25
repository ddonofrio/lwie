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
- **Missing.** Every run on the Mac mini, for the guesses and for the time.

## History

- 2026-12-24 · Opened before any run on a device. The kernels ran on Linux as C++ with stand-ins for Metal, on a random draft of two layers with the real dimensions, against the scalar form. This checks the formulas and no property of the device. Of 35 rows of guesses near and past the end of the window, all had the same 16 candidates with the window in FP32, and 32 with the window in FP16. Without the second BF16 rows, 8 of 21 rows of another set had the same candidates. FP32 is the default until the device says what it costs.
- 2026-12-24 · The head kernel now reads the order of the dense products, still before any run on a device. In the same emulation all 35 rows of guesses kept their candidates and their scores.
- 2026-12-24 · The review of the kernels asked for a device test against the scalar form. It has one layer and 2,090 rows, past the end of the window, and passes in the emulation.

## Next step

Record every start of the recorded texts on the Mac mini, compare them, and time the arms.
