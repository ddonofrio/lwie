# QWEN4-74 · How far are the dense products of a prompt from the matrix units' peak?

**Status.** Confirmed · **Stage.** Device test · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows · **Opened.** 2026-12-25

## Reason

[Issue #169](https://github.com/ddonofrio/lwie/issues/169). It follows [QWEN4-43](qwen4-43.md).

- **LWIE reads 4,000 tokens in 2.69 s, and Splash in about 1.41** through its server. The device computes for 99.9% of that time.
- **The products of the recurrent and of the attention blocks take 26% of it, and the 80 mixes 14%.** By the design's count of operations the recurrent products are already the fastest stage, at about 14e12 products a second, and the mixes run at 7. [The breakdown](https://github.com/ddonofrio/lwie/issues/54#issuecomment-8062298417) has the times.
- **Nobody has measured the peak** of the matrix units with these shapes.

## Explanation

| Field | Record |
| --- | --- |
| Observation | A product of a chunk decodes 64 inputs for 64 rows in registers, and moves its sums in and out of the matrix units for each set of 16 rows |
| Mechanism | Weights that wait in threadgroup memory leave the registers to one product of 48 rows, which reads its rows from the buffer. The bytes of the next weights come while the units multiply. Competing explanations for a slow product: the decode, the way of the bytes from memory, few outputs for 16 cores, or the change of kernels |
| Prediction | The staged form is faster on every matrix, most where the outputs are few, and comes near a product that decodes nothing |
| Limit of the gain | The same products with weights decoded once (`peak`), and also over the same rows (`peak-one-place`) |
| Control | The kernel of the prompt pass, with 4 sets. Splash's kernel for many rows, from its own library, over the same weights and rows |
| Inputs | The model's weights and random rows |
| Invariants | Forms that differ only in how they divide the work give the same bits. Every form stays within the limit of the products of a pass |
| Falsifier | On every matrix, today's kernel is within 5% of the faster of the peak and Splash's kernel |
| Measurement | GPU time of one command, products one after another, 6 rounds in mirrored orders, each after a command that is not measured. Then the products of nine blocks in the order of a chunk |
| Decision | If the falsifier holds, the products stay as they are. If not, the fastest form of each matrix runs in whole prompts of 4,000 and 32,000 tokens, twice in mirrored order, and stays where they gain |

## Evidence

- [The forms](../../modules/apple-m5-pro/qwen4/compute/src/prompt/staged.metal) and [their test](../../modules/apple-m5-pro/qwen4/compute/tests/prompt_product.rs)
- [The timing program](../../modules/apple-m5-pro/qwen4/compute/examples/dense_time/run/prompt.rs)
- [Commands](../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#time-a-change-of-kernel)
- Splash at `4250b866`: `runtime/metal/kernels/shared/gguf_linear.metal:82-130` and `:249-335`, `runtime/ops/KernelSelection.cpp:524-565`

## Forms

| Form | Weights | Rows | Sums |
| --- | --- | --- | --- |
| `sets-N` ([code](../../modules/apple-m5-pro/qwen4/compute/src/prompt/product.metal)), the first one | 64 inputs in registers, written into the operand again for each of N sets of 16 rows | Loaded by the lanes | In and out of the matrix units for each set |
| `staged-H-S` ([code](../../modules/apple-m5-pro/qwen4/compute/src/prompt/staged.metal)) | In threadgroup memory, for one product of H rows by each of S SIMD groups | Read by the matrix units | Stay in the matrix units |
| `staged` with `-batch-32` | 32 inputs at a time, in half the threadgroup memory | | |
| `staged` with `-gather` | | | Meet in threadgroup memory, and a lane stores four neighbors at once |
| `held-N-S` ([code](../../modules/apple-m5-pro/qwen4/compute/src/prompt/held.metal)) | 32 or 64 inputs written once into operands that N sets take | Loaded by the lanes, or `direct` | Stay in the matrix units |

`held` came from [the routed experts](https://github.com/ddonofrio/lwie/issues/170), where the repeated write of the weights took a fifth of the time.

## Results

### First run, at d06a18b9

Milliseconds of eight matrices, and 1e12 products a second in brackets. The best staged form had one product of 64 inputs (`step-64`).

| Matrices | `sets-4` | Best staged form | The same without its decode | Splash |
| --- | ---: | ---: | ---: | ---: |
| Q5_K 2,048 to 12,288 | 55.64 (7.4) | 43.99 (9.4) | 34.63 (11.9) | 32.73 (12.6) |
| Q8_0 4,096 to 2,048 | 17.71 (7.8) | 14.18 (9.7) | 11.62 (11.8) | 10.81 (12.7) |
| Q8_0 2,048 to 8,192 | 34.39 (8.0) | 28.79 (9.6) | 23.94 (11.5) | 22.10 (12.4) |
| Q8_0 8,192 to 260 | 5.14 (6.8) | 4.37 (8.0) | 3.68 (9.5) | 3.26 (10.5) |
| Q6_K 256 to 8,192 | 5.38 (6.4) | 5.52 (6.2) | 4.46 (7.7) | 2.93 (11.7) |
| Quantized products of nine blocks | 111.6 | 94.4 | | 71.8 |

- **The falsifier does not hold.** The peak is about 12 to 12.7, not the 17 of the design, and Splash's kernel works at it.
- **Weights shared by several SIMD groups lose** 13% to 390%, so that switch is gone. 64 rows lose 24% or more, and 32 rows gain nothing over registers.
- **A whole prompt of 4,000 tokens takes 2,564 ms with `staged-48-2-subnormal` against 2,678**, two visits, 11 ms between equal arms. The recurrent products give most of it, 551 to 450 ms. The second product of a mix and the n-gram table lose, so one form for all matrices is not the best choice.
- `staged-48-2-subnormal` is the default since. It took 2,466 against 2,552 ms in another run, and the fidelity gate passes with it.

### Second run, at dc53fe68

[The report](../../benchmarks/results/qwen4-prompt-products/README.md) has the tables.

- **Two changes close the gap: batches of 32 inputs and gathered outputs.** The products of nine blocks go from 104.2 to 75.8 ms, and to 74.3 with the best form of each matrix. Over the quantized ones, that takes 72.6 ms and Splash's kernels 72.8 in the same run.
- **The prediction named the wrong cause.** The staged weights alone did not bring the rate of the units. Half the threadgroup memory takes off 15 ms and the store of the outputs 21, each on its own. Why was not measured. Smaller threadgroups can let more of them run at once, and a lane that stores what it holds writes scattered values.
- **Held weights win only for BF16 matrices and for few outputs**, by 5% to 16%.
- **Whole prompts take 1,658 against 1,856 ms at 4,000 tokens and 14.24 against 15.78 s at 32,000**, with one form for all matrices.
- **Outputs in BF16 would take 3% off the products at most**, and the kernels after them would have to read them. They stay in FP32.

`Selection::ByMatrix` is the default: `held-2-1-subnormal` for BF16 matrices and up to 256 outputs, `staged-48-1-batch-32-gather-subnormal` for the others. Since `cb104b04` the output matrices have four SIMD groups, as the last run explains.

### Third run, at cffdf352

- **The default passes the fidelity gate**: 95.34% of first choices and 96.12% of odds.
- **It takes 1,700 ms at 4,000 tokens against 1,894** for `staged-48-2-subnormal`, two visits.
- `mixes-staged` took 1,678 ms, but its two visits are 47 ms apart, so it stays open.

### Fourth run, at dba6e365

- **The products keep every bit.** The rows and scores of the gate are equal byte for byte with the default, `staged-48-2-subnormal` and `sets-4`.
- **The choice by matrix and one form for all are level** in whole prompts of both lengths.
- **The router gains from the same idea.** [QWEN4-77](qwen4-77.md) has it.

### Beside Splash with the fan at its maximum, at 3d7f3ecb and e35dcb45

`dense_time beside` times every quantized matrix of a prompt in both engines' kernels, in one process. One process met [the rule for steady runs](../../benchmarks/steady.md). Four were refused at 99 to 101 °C, and their ratios agree.

- **Nine blocks take 66.7 ms in LWIE and 66.2 in Splash.** An earlier gap of 5% to 9% in all Q8_0 matrices came from a clock that fell with the heat.
- **One matrix trails, by 9%: the first of a mix**, Q8_0 8,192 to 260. [QWEN4-78](qwen4-78.md) goes on with it.
- **Four SIMD groups in a threadgroup may take 2% off the output matrices**, Q8_0 4,096 to 2,048. That is 0.4 ms of the nine blocks, but only in refused processes, so the choice waits for a cooler run.

[The table](https://github.com/ddonofrio/lwie/issues/91#issuecomment-8079031519) has every matrix.

### Four SIMD groups in whole prompts, at cb104b04

The products alone reach 100 °C even in runs of 19 s, so whole prompts decide. Fan at its maximum, High Power, two accepted processes of 8 visits, prompt ms less those of the default in the same visit:

| Tokens | Default | Equal arm | Four SIMD groups | Visits that gain |
| ---: | ---: | ---: | ---: | ---: |
| 129 | 236 | +2.15, +0.30 | -0.15, -0.80 | 8 of 16 |
| 257 | 300 | +1.70, -1.80 | +0.65, +2.75 | 5 of 16 |
| 449 | 376 | +1.40, -2.80 | -0.45, -0.10 | 10 of 16 |
| 1,025 | 400 | +0.10, +0.00 | +1.75, -0.25 | 7 of 16 |
| 4,000 | 1,456 | +0.40, +0.40 | **-1.45, -0.45** | **14 of 16** |

At `94887594`, four more accepted processes of 10 visits, two in each order of the arms, ask whether short prompts lose. One SIMD group, ms less the mean of the default and its equal arm in the same visit:

| Tokens | Default | One SIMD group [quartiles] | Visits where one is slower |
| ---: | ---: | ---: | ---: |
| 257 | 278 | +0.40 [-0.30 +1.37] | 25 of 40 |
| 449 | 286 | -0.27 [-0.65 +0.76] | 17 of 40 |
| 1,025 | 400 | -0.08 [-1.00 +1.04] | 20 of 40 |

- **The output matrices take four SIMD groups at every length** (`Form::OUTPUTS`). The gain is about 1 ms at 4,000 tokens, and prompts of 257 to 1,025 tokens are level with either.
- These short prompts never keep the GPU busy for a whole sample, so the testbed judged their heat (87 °C at most) and the fan, but not the clock.
- **Six refused processes with the products alone agree**: 0.3 to 0.5 ms less of 68 over nine blocks in each.
- **The first token and its lead are the same** at every length.

## Next step

None for these matrices. The quantized products are level with Splash's.
