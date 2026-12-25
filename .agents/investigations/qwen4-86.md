# QWEN4-86 · Do the routed experts run faster from Splash's order of the codes?

**Status.** Rejected · **Stage.** Device test · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, replies of 1 to 8 rows and prompt chunks of 64 to 2,048 rows · **Opened.** 2026-12-25

## Reason

[Issue #193](https://github.com/ddonofrio/lwie/issues/193). [QWEN4-81](qwen4-81.md) found Splash's first product of a prompt 5% to 10% faster than ours, by a fixed time for each threadgroup, and ruled out the table of code pairs and the decode of the scales.

## Explanation

| Field | Record |
| --- | --- |
| Observation | At 256 rows gate and up take 0.694 ms for a block and chunk, and Splash's 0.616. At 2,048 rows, 3.266 and 3.050 |
| Mechanism | Splash keeps 64 rows side by side for each 32 inputs, 16 bytes each. Our store keeps 32 rows for each 64 inputs, 32 bytes each. So two neighboring threadgroups share a stretch of 1,024 bytes in Splash, and a lane finds the bytes of one step nearer together. Competing explanation: the difference lies in the code that the compiler makes, and then the order changes nothing |
| Prediction | `wide` takes 5% or more off gate and up of a prompt at 256 to 2,048 rows. No prediction for replies |
| Control | The `tiles` order, in the same process and command order |
| Invariants | Every bit of the result. The store keeps its number of slots |
| Falsifier | Gate and up of a prompt gain less than two equal arms differ |
| Measurement | `prompt_experts` beside the control and Splash's kernels, and `expert_step_time` over the chain of 40 blocks with every expert in memory and with missing ones |
| Decision | An order goes in if prompts or replies gain and neither loses. Neither order does, so `tiles` stays |

## Orders of gate and up

| Order | Rows side by side | Inputs of a row together | Result |
| --- | ---: | ---: | --- |
| `tiles` | 32 | 64, in 32 bytes | The control |
| `wide`, Splash's | 64 | 32, in 16 bytes | Prompts gain, replies of one row lose |
| `broad` | 64 | 64, in 32 bytes | Level in both |

## Evidence

- **A missing expert pays no extra byte for another order (count).** The device already rewrites the 1,114,112 bytes of gate and up from the order of the file, which is one more. All orders have the same loads and stores of 8 bytes, to other addresses.
- Every bit is equal in the kernels of a prompt, in the chained pass and in the whole expert step, in the emulator and on the Mac mini. The code and its tests are commit `dd9c0a32`, in the history of the pull request.

Gate and up of a prompt on the Mac mini, milliseconds of the device for a block and a chunk. The first three columns are the run at `dd9c0a32`, and the last two that at `ae64fbfa`:

| Rows | `tiles`, twice | `broad` | `wide` | `wide` | Splash |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 0.403, 0.398 | 0.398 | 0.376 | 0.382 | 0.376 |
| 256 | 0.689, 0.687 | 0.687 | 0.665 | 0.664 | 0.614 |
| 2,048 | 3.271, 3.261 | 3.270 | 3.238 | 3.236 | 3.052 |

The expert step of 40 blocks, every expert in memory: milliseconds against the control of the same round, medians of 32 rounds (`wide` also has the 16 rounds of the first run):

| Rows | Control | The control again | `broad` | `wide` |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3.345 | -0.004 | +0.005 | +0.072 and +0.053 |
| 2 | 4.633 | +0.001 | +0.014 | +0.010 and +0.040 |
| 4 | 6.534 | +0.003 | -0.010 | +0.001 and +0.009 |
| 8 | 9.125 | -0.000 | +0.022 | -0.011 and -0.007 |

With 8,866 slots and missing experts, one row takes 3.795 and 3.786 ms with `tiles` and 3.865 and 3.850 with `wide`.

## Results

- **`wide` helps a prompt, by less than predicted:** 6% of gate and up at 64 rows, 3% at 256 and 1% at 2,048. That is about 0.9 ms of a prompt of 256 tokens and 1.1 ms for each chunk of 2,048 (*arithmetic over 40 blocks*). The first token takes 335 ms at 256 tokens.
- **A reply loses with it at one row:** 0.05 to 0.07 ms of 40 blocks in each of three comparisons. The other sizes are level.
- **The store has one order for both**, and the two effects are of the same size: a reply with 15 passes of one row loses what its prompt gained.
- **A second copy of gate and up, one for each use, is no way out.** It would take the slots that the store lives on: 1.1 of the 1.7 MB of an expert.
- **`broad` tells which half of the change matters.** With 64 rows side by side and the 32 bytes of a run together, nothing changes. So both effects come from cutting a run into two groups of 32 inputs.
- **The order explains most of Splash's lead at 64 rows, a third at 256 and an eighth at 2,048.** The rest is not explained.

## History

- 2026-12-25 · Opened with `wide` written and no time measured.
- 2026-12-25 · First run at `ae64fbfa`: `wide` gains in prompts and loses in replies of one row.
- 2026-12-25 · New hypothesis: the reply loses because a lane reads a run from two places, and the prompt gains because neighbors share a stretch of memory. `broad` would then keep the gain without the loss. The run at `dd9c0a32` refuted the second half.
- 2026-12-25 · `expert_step_time --arms 0,4,1,6` stopped with an error at `ae64fbfa`. Its passes alone ran over routes that still had missing experts. The program now runs a pass twice before them.

## Next step

None. Another order pays only if the kernel of one row reads groups of 32 inputs without a loss, and the prize is about 1 ms of a prompt.
