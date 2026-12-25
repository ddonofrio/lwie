# QWEN4-79 · Can the routed experts of a prompt chunk run at the rate of the matrix units?

**Status.** Confirmed · **Stage.** Device test · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows · **Opened.** 2026-12-25

## Reason

[Issue #170](https://github.com/ddonofrio/lwie/issues/170). The routed experts are the largest stage of a prompt: 802 of 2,689 ms at 4,000 tokens, 529 for gate and up, 247 for down and 26 for the sum ([the breakdown](https://github.com/ddonofrio/lwie/issues/54#issuecomment-8062298417)). The device is busy 99.9% of the time, so only the kernels can shorten it.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The two products run at about 10 million million operations a second. The products of the recurrent blocks reach 14 in the same prompt, and Splash's whole prompt implies 13 to 15 |
| Mechanism | A group of the first product copies the rows of its tile into threadgroup memory for every 64 inputs. Its 256 threads meet at two barriers each time, 64 in all, and the matrix units idle meanwhile. Competing explanations: decoding the weights sets the time, and then larger tiles win; or tiles that are not full do, and then the rows of a whole group win |
| Prediction | With the rows read in place, the first product takes at least 25% less time. Tiles of 32 rows are no slower than 64. The second product gains less, because it copies nothing |
| Limit of the gain | At 17 million million operations a second both products take 0.48 s at 4,000 tokens, 0.3 s less than today. *Arithmetic of the design, not a measurement* |
| Control | The present form, `copied`, in the same command order, and Splash's kernels over the same routes |
| Inputs | Blocks 3 and 20 of the model, recorded routes of prompts, four chunks of 2,048 rows. Every expert in the store, and half of them in rooms |
| Invariants | Forms with steps of 16 inputs and FP32 outputs give the bits of the control. The others stay within the limits of the prompt tests |
| Falsifier | `pair` takes no less time than `copied` by more than the spread between the first and the last visits |
| Measurement | Device time of a command with the sort, the tiles, both products and the sum of every chunk and block, and of each stage alone. Then the first token at 4,000 and 32,000 tokens, in mirrored order |
| Decision | `ExpertForm::BEST`, which is `pair-hold32-step32-once-bf16`, over the rows of a whole group. On by default since the fidelity gate by the prompt route passed |

The issue's stop rule closes this if the present form is within 5% of the faster of the peak and Splash.

**Splash**, read at `4250b866`: tiles of at most 32 rows, one SIMD group for gate and one for up, rows loaded from where they lie, one barrier after the walk (`runtime/metal/kernels/common/moe_matrix_tile.h`, `runtime/metal/kernels/shared/moe_gguf.metal`). A group of the second product runs four sets of 64 outputs in turn. Its documents say that tiles of 64 rows took 1% to 11% longer (`docs/internals.md`).

## Forms

`ExpertForm` names them ([the code](../../modules/apple-m5-pro/qwen4/compute/src/prompt/form.rs)).

| Part of the name | Change |
| --- | --- |
| `copied` | The present form: eight SIMD groups, and a copy of the rows |
| `pair` | One SIMD group for gate and one for up, rows in place |
| `both` | One SIMD group for both, which loads each row once |
| `1` to `8` | Sets of 16 rows that share one decode |
| `step32` | Products of 32 inputs in place of 16 |
| `outN`, `turnsN` | SIMD groups, and turns, of a threadgroup of the second product |
| `each` | Each lane decodes the scales of its four outputs of the second product. Otherwise a lane does it once for the four that use them |
| `once` | The same for gate and up, where each lane decodes those of its four outputs otherwise |
| `wide` | The longer decode of 4-bit codes |
| `hold32`, `hold64` | The weights of 32 or 64 inputs wait in operands of the matrix units while every set of rows takes them. Without it each set writes them into the operand again |
| `grouped` (a switch of the pass) | Tiles over the rows of all the chunks of a group, so fewer are not full and the kernels start once for the group |
| `bf16` | Outputs in BF16, half the bytes to write and to add |

## Evidence

- Emulator on Linux, 150 rows and 14 experts in slots and in a room, tiles of 1 to 128 rows: every form with steps of 16 gives the bits of the present one, and the largest root mean square against scalar products is 2.1e-3, that of BF16 outputs ([the test](../../modules/apple-m5-pro/qwen4/compute/tests/prompt_experts.rs)).
- Mac mini: the same test, and four of the five prompt tests. The fifth stopped at a kernel of another issue that did not compile, and is fixed since.
- [The times](../../benchmarks/results/qwen4-prompt-experts/README.md) on the Mac mini.
- Emulator, every form of the pass joined: a prompt leaves what plain steps leave, and no bit depends on the store. The forms over a whole group give the bits of single chunks.
- Fidelity by the prompt route on the Mac mini, every form joined: 95.90% of first choices and 96.24% of odds. The marks are 94.51% and 95.07%.

## Results

| | Before | `pair` | With `hold32` and the rest | Splash |
| --- | ---: | ---: | ---: | ---: |
| Both products, ms a block and chunk | 9.33 | 6.75 | 4.82 | 4.59 |
| First token, 4,000 tokens, ms | 2,721 | 2,571 | 2,381 | |
| First token, 32,000 tokens, ms | 23,307 | | 20,412 | |

- **The prediction on the copy held in part.** Without it the first product takes 23% less, not 25%, and tiles of 32 rows are the best.
- **The larger cause was not in the hypothesis.** Both products wrote the same weights into the operand of the matrix units once for each set of rows. Splash writes them once. With that change the first product takes 20% less again and the second one 19%, with the same bits.
- **More rows a decode lose**, held or not: 64 rows take 21% longer than 32.
- **One SIMD group for gate and up loses**: its products take 27% longer. It holds twice the operands.
- **The rows of a whole group stay**: without them a prompt of 32,000 tokens takes 18,795 ms, and 18,276 with them. One visit each, with every form joined.
- **With every new form of the pass** the first token takes 1.90 s at 4,000 tokens and 16.1 s at 32,000. The experts then take 236 ms for gate and up, 113 for down and 33 for the sum at 4,000 tokens.
- **What is left:** the first product is 7% behind Splash's, and the second one 2%.

## History

- 2026-12-25 · Opened before the first run on the Mac. The kernels, their test and the timing program are written.
- 2026-12-25 · First run on the Mac. `pair` won, but Splash's first product took 3.05 ms against its 4.80. Reading that kernel again showed the weights that stay in the operand.
- 2026-12-25 · `hold32` written, tested and timed in the same turn.
- 2026-12-25 · Joined with the other forms of the pass. The fidelity gate passed.

## Next step

Rows in int8, which M5 matrix units multiply faster than BF16 by Splash's documents. They cost some fidelity, so the gate decides.
