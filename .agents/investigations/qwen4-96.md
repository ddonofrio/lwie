# QWEN4-96 · Does the scan of a Qwen4 prompt's state wait for its registers?

**Status.** Rejected · **Stage.** Kernels timed, code removed · **Scope.** Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows · **Opened.** 2026-12-28

## Reason

[Issue #205](https://github.com/ddonofrio/lwie/issues/205). The scan of `state_joined` takes 40.6 ms a chunk and that of `state_blocks` 31.3 ([QWEN4-76](qwen4-76.md)). Its extra bytes explain about 1.7 ms of the difference.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The longer scan also makes its values and its output rows |
| Mechanism | Its lanes hold 64 sums of the state all the time. The weights and the rows of the convolution, and what the rows read until their squares arrive, add 24 more. And it takes each value from another row, 48 KB away, one at a time, and stores each output the same way |
| Competing | The arithmetic of the convolution, two sigmoids and the norm. `state_blocks` does it in kernels of its own, where the memory hides it. Then no arm gains |
| The form | `Forms::STATE_HELD`. The values of a block and what its rows read wait in 16 KB of threadgroup memory. They are made and used four channels of a row at a time, as memory has them, with a quarter of the loads and stores of the device |
| Arms | `joined-values` holds the values alone, `joined-lines` what the rows read, `joined-held` both |
| Prediction | 3 to 5 ms a chunk less in the scan with both. That is 0.4% to 0.7% of the first token |
| Invariant | Every operation stays, in the same order, so the same bits. One barrier a block, as before |
| Falsifier | `joined-held` gains less than 0.5 ms a chunk |

## Evidence

In the emulator of the Mac code the three arms leave every bit of the state and of the output rows of `state_joined`, over chunks of 130, 64, 16, 1 and 5 rows. So they do with `EMU_APART`, which shows a missing wait between SIMD groups. A whole prompt of the small model keeps its bits too.

On the Mac mini with M5 Pro, 2026-12-28, each form ran twice in mirrored order, in a process of its own. Median milliseconds of a chunk of 2,048 rows:

| Form | Scan | Whole stage |
| --- | ---: | ---: |
| `joined`, the default | 40.69, 40.69 | 49.68, 49.64 |
| `joined-lines` | 41.53, 41.49 | 50.50, 50.51 |
| `joined-held` | 45.69, 45.71 | 54.68, 54.73 |
| `joined-values` | 47.93, 47.92 | 56.93, 56.96 |

- **Every arm loses**, by 0.85 to 7.29 ms a chunk. So the registers are not what the scan waits for.
- `joined-values` and `joined-held` also left other bits there. *The likely cause, from reading:* two SIMD groups wrote different places of one `float4` in threadgroup memory, by an index. Such a write can load and store the whole vector, and one group then undoes the other's. A repair would write scalars, and was not tried, because the form loses.
- The runs were too short for `steady.py` to judge their clock. Both runs of each form agree within 0.05 ms.

The raw times are in `~/lwie-rows-results-6` on the Mac mini.

## What the emulator missed

The emulator of the Mac code stores one place of a vector alone, so it kept every bit. `EMU_APART` does not show it either. Two SIMD groups that share a vector in threadgroup memory have to write scalars.

## History

- 2026-12-28 · Opened, written and tested in the emulator.
- 2026-12-28 · Rejected on the Mac mini. The code is out, and was never on GitHub.

## Next step

None. It reopens with a cause for the 9 ms between the two scans that is not the registers of the values or of what the rows read.
