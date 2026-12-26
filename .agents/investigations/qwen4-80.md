# QWEN4-80 · Do rows of 8 bits make the routed experts of a prompt faster than BF16 allows?

**Status.** Rejected · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows · **Opened.** 2026-12-25

## Reason

The second round of [issue #170](https://github.com/ddonofrio/lwie/issues/170). [QWEN4-79](qwen4-79.md) brought the two products from 9.3 to 4.8 ms a block and chunk. They run at 10.7 million million products of a weight and a value a second. The same kernels with one decode for all rows, which gives wrong results, reach 13.1. The whole prompt with every new form takes 236 ms for gate and up and 113 for down at 4,000 tokens. The design counts about 70 ms still open there. So with BF16 rows no form can take much more than a fifth off, and the rows that do not fill a set of 16 are a part of that.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The rate of the best BF16 form is four fifths of the rate without decodes. Splash's documents say that the M5 multiplies int8 at twice its BF16 rate, and that its int8 expert passes take 8% to 22% less than BF16 ones at 2,048 rows on other models (`docs/internals.md` at `4250b866`, "Int8-activation prefill"). *Their figures, not ours* |
| Why Splash's expert passes cannot run here | Its int8 passes need the routed and the shared experts in one of two formats (`ops::moeInt8Experts`), and this file has IQ4_XS, Q4_K and Q8_0 |
| Why Splash rounds no rows of this model | `--activations` is `bf16` by default here (`runtime/model/Qwen4Exp.hpp:218`), because the int8 paths "take nothing off its prompts while moving its logits most of any precision option" (`docs/internals.md:899`). Those paths are its Q8_0 projections, since the expert passes never take this file. So the reason of time does not reach the routed experts, and the one of fidelity is a warning: **the gate runs before anything else is built on these forms** |
| Mechanism | The codes of both formats are whole numbers of 8 bits: IQ4_XS has 16 values from -127 to 113, and Q4_K counts from 0 to 15. So only the rows round, 32 inputs to a scale, as the weights have it. The sums of 32 products are exact in 32 bits. Competing explanation: the decode and the scales of each 32 products set the time, and then nothing is won |
| Prediction | Both products take at least 15% less time than `pair-hold32-step32-once-bf16` |
| Cost | Precision of the rows. On random rows the outputs differ from scalar products by 8.5e-3 (root mean square), against 2.1e-3 for BF16 with rounded outputs |
| Control | `pair-hold32-step32-once-bf16` in the same command order, and the matrix units alone over both kinds of rows (`peak-16`, `peak8-16`) |
| Inputs, order, measurement | Those of QWEN4-79 |
| Invariants | The bits do not depend on the chunks of a group, on the sets of rows or on what the store holds |
| Falsifier | Neither `int8` nor `int8out` takes less time than the control, or the fidelity gate by the prompt route fails |
| Decision | **Rejected.** Every form takes longer than the control, so neither whole prompts nor the gate ran, and the kernels did not enter `main` |

## Forms

They are parts of an `ExpertForm` name, and need `pair` and `hold32`.

| Part of the name | Change |
| --- | --- |
| `int8` | A small kernel rounds the rows of the chunk. The first product rounds its hidden rows as it stores them, and its 32 outputs are one group of the second product's inputs |
| `int8out` | The first product keeps BF16 rows, and only the second one reads 8 bits |

The codes and their scales lie in the memory of the hidden rows, which BF16 fills and 8 bits do not. So the forms take no more memory.

## Evidence

- Mac mini, 2026-12-25, the kernels alone over recorded routes, two blocks and four chunks, six rounds: the table below. [All values](../../benchmarks/results/qwen4-prompt-experts/kernels.tsv), commit `b9407634`. That commit stayed local, with one line of the timing program corrected there.
- The test of the outputs passes on the Mac mini and in the emulator: within 9.0e-3 of scalar products for `int8` and 6.4e-3 for `int8out`, with 1, 2 and 4 sets.

## Results

Milliseconds of the device for a block and a chunk, every expert in the store.

| Form | Gate and up | Down | Both |
| --- | ---: | ---: | ---: |
| `pair-hold32-step32-once-bf16`, the control | 3.26 | 1.57 | 4.82 |
| The same with `int8out` | 3.31 | 2.45 | 5.76 |
| The same with `int8` | 4.38 | 2.43 | 6.81 |
| The same with `int8` and four sets | 5.26 | 2.77 | 8.04 |
| Matrix units alone, BF16 | | | 3.95 |
| Matrix units alone, 8 bits | | | 1.97 |

- **The matrix units do multiply 8 bits twice as fast**: 26.2 against 13.1 million million products a second.
- **The rest costs more than they save.** Beside the matrix units alone, `int8` takes 4.8 ms and the control 0.9.
- **Likely cause, not timed apart:** the scale. BF16 weights carry it, and the matrix units add up all inputs. With 8 bits the shader takes the sums out after every 32 inputs, turns them into FP32 and multiplies them by the scales of the weights and of the row. That is one such step for every 32 products.
- The control ran before and after the 8-bit forms, 6.475 and 6.461 ms with sort and sum. They ran apart because the program stops when two forms differ by more than 1e-2.

## History

- 2026-12-25 · Opened, with the kernels and their test written, before the first run on the Mac.
- 2026-12-25 · Timed on the Mac mini and rejected by the stop rule.

## Next step

None for these forms. **Not tried:** weights rounded again to 8 bits with one scale for 256 inputs, which would leave an eighth of the work with scales. An estimate gives 3.3 to 3.6 ms for both products. It would lose more precision than the BF16 form, so it is a trade of fidelity for time and could not be the default without a decision.
