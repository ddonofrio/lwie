# QWEN4-96 · Does the scan of a Qwen4 prompt's state wait for its registers?

**Status.** Open · **Stage.** Written, off · **Scope.** Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows · **Opened.** 2026-12-28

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

## Next step

`benchmarks/results/qwen4-prompt-rows/turn.sh state-tests`, then `state`, on the Mac mini.
