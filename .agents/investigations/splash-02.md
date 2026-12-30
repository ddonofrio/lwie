# SPLASH-02 · Read packed Q8_0 weights in prompt products

**Status.** Confirmed · **Stage.** Used by default · **Scope.** Qwen3.5 on Apple M5 Pro, FP16 prefill · **Opened.** 2026-12-23

## Reason

Raised by the Splash study [SPLASH-01](splash-01.md) for issue [#21](https://github.com/ddonofrio/lwie/issues/21).

## Explanation

FP16 prefill expands each Q8_0 tensor into a device buffer per block, about 28 GB of avoidable traffic per block by estimate. Splash decodes into the registers of the matrix product and reports twice the product rate with int8 operands on M5. Variant 02a is exact. Variant 02b rounds activations and enters only for cases whose token IDs and delivered bytes equal the FP16 path. The full experiment record is in the [study note](../../modules/splash/prefill.md).

## Evidence

- Record and plan: [Splash study, prefill.md](../../modules/splash/prefill.md)
- Code of 02e: [prefill_shared.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_shared.rs) interleaves recorded blocks, [prefill.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs) lays out their memory and [native_hybrid.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs) records and replays them
- Check: [prefill_shared_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_shared_check.rs) compares outputs, live state, memory and time on the loaded model
- The refuted kernels and their checks are in [commit 1b45e0c](https://github.com/ddonofrio/lwie/tree/1b45e0cd37719add9baa7c8dc81ae2c6df74c4cd/modules/apple-m5-pro/qwen3.5/compute/src). The [scalar reference](../../modules/apple-m5-pro/qwen3.5/compute/src/int8_operands.rs) for 02b stays.
- Issue [#28](https://github.com/ddonofrio/lwie/issues/28)
- Raw data of the M5 Pro runs: `.build/int8-prefill-evidence` in the maintainer's checkout

## History

- 2026-12-23 · Opened from the Splash study with the record written before implementation.
- 2026-12-23 · Moved to Prototype. Both variants run for the feed-forward projections behind an explicit choice, and the default stays `prefill-fp16`. The recheck of the plan against the code changed four points, listed in the [study note](../../modules/splash/prefill.md#what-the-device-showed). Device measurements are pending.
- 2026-12-23 · A review of [pull request 32](https://github.com/ddonofrio/lwie/pull/32) tightened the protocol: an unchanged control arm, eight matched rounds, sampled fixtures and Metal allocation. It also set the consequence of a 02a result that is not bit-equal and raised the scope question below.
- 2026-12-23 · macOS CI compiled the kernel source. Its GPU could not build the pipelines, so the scalar comparison waits for the M5 Pro. The output comparison now covers 1,024 tokens and runs apart from the timing.
- 2026-12-23 · The maintainer asked for a verdict per prompt length and for better approaches before any rejection. The checks now cover prompts from 256 tokens and blocks from 64 positions.
- 2026-12-23 · On the M5 Pro both kernels matched the scalar references in the three layouts, after a fix to the test's own FP16 decoder.
- 2026-12-23 · Product rates of the first kernels, two runs of eight rounds. 02a is bit-equal in all eight shapes. In blocks of 2,048 positions the staged product takes 7.9 to 8.2 ms plus 0.54 ms of expansion, 02a takes 12.9 to 13.8 ms and the int8 product 51 to 58 ms. 02a wins only in blocks of 64. The int8 kernel runs at 3 to 5 TFLOP/s against 24 to 26 for FP16, so this kernel is refuted and the reason is open.
- 2026-12-23 · Weight staging takes 11.6% to 11.9% of the stage time of a 10K prompt, not the 2% that would refute the idea. The expansion moves about 280 GB/s for 0.54 ms, while the product reads its weights at about 13 GB/s. That suggested **02c**, below.
- 2026-12-23 · **02b refuted by its invariant.** With int8 operands, 3 of the 10 output comparisons that ran int8 changed a token: the 3,000-token code prompt, greedy at output 374 and sampled at 171, and the 4,252-token prose prompt, sampled at 29. The prompts of 1,024, 2,048 and 10,000 code tokens kept all 1,024 outputs, so no prompt length predicts equality. A faster int8 kernel would not change this, because the rounding of the activations does. 02a kept every output and state bit.
- 2026-12-23 · **02c refuted at the product level.** The overlapped pair takes the same time as both dispatches in turn at all eight shapes, within the spread. A likely reason is that the GPU issues the threadgroups of the second dispatch after those of the first. That suggested **02d**, below.
- 2026-12-23 · **02d saves time in one shape only.** With 12,288 × 4,096 weights the fused dispatch takes 0.3 ms less at 1,024 positions (6% to 8%) and 0.26 to 0.29 ms less at 2,048 (3%), in both runs. With 4,096 × 12,288 the change is -1% to +0.5%, and at 256 positions both shapes lose 3% to 11%. Results are bit-equal. Two of the three feed-forward expansions of a layer could gain, which bounds the whole prompt at about 1.5%. **Estimate.**
- 2026-12-23 · With the cost of an expansion hard to hide, **02e** removes expansions instead. 02c is out of the code.
- 2026-12-23 · **02e works.** Eight matched rounds against `Staged`, at 4e78da4 with a full workspace per block. Three blocks per expansion save 13.0% at 500 tokens, 7.8% at 1,000, 8.7% at 2,048, 4.1% at 2,500, 6.7% at 3,000, 7.2% at 4,252 and 3.0% (219.5 ms, 210 to 225) at 10,000. A 300-token prompt has one block and does not change. Every sample from 500 tokens up favours it and the A/A difference stays within 1.4 ms in the median. Each expansion round that a prompt avoids saves about 75 ms. Greedy and sampled outputs over 128 tokens and the live state are bit-equal at eight prompts. Blocks of 4,096 positions lose 10% to 13% from 3,000 tokens up. The profile shows `stage_weights` at 537 ms with two blocks against 986 ms.
- 2026-12-23 · A full workspace costs about 350 MB per further block. The next build lets the blocks take turns by layer when that needs less memory: all tensors of a layer expand first (336 MB) and each further block keeps 64 MB.
- 2026-12-23 · **The layout by layer keeps the gain.** Commit 1b45e0c, eight matched rounds up to 10,000 tokens and four at 100,000. Time saved against `Staged`, median and range:

  | Prompt | `Staged` | 4 blocks | 8 blocks | Scratch, 8 blocks |
  |---|---|---|---|---|
  | 500 | 595 ms | 76.1 ms | 75.6 ms (68.9 to 88.3), 12.7% | 5.5 MB |
  | 2,500 | 1,834 ms | 75.1 ms | 75.7 ms (70.8 to 76.9), 4.1% | 77 MB |
  | 3,000 | 2,238 ms | 149.4 ms | 149.6 ms (139.6 to 158.2), 6.7% | 165 MB |
  | 4,252 | 3,093 ms | 224.1 ms | 224.2 ms (221.5 to 230.2), 7.2% | 380 MB |
  | 10,000 | 7,248 ms | 224.3 ms | 301.3 ms (296.3 to 307.6), 4.2% | 596 MB |
  | 100,000 | 100,359 ms | 3,020 ms | 3,413 ms (3,260 to 5,151), 3.4% | 805 MB |

  Every shared sample is faster than its matched control. Up to 10,000 tokens the A/A spread is under one fifth of each gain. At 100,000 it is not when all rounds count: the first control sample took 1.7 s longer than the other three, and the A/A differences span 1,814 ms. In the other three rounds they span 247 ms and eight blocks save 3,260 to 3,429 ms. The scratch exists only while a prompt runs.
- 2026-12-23 · Outputs and live state are bit-equal at seven prompts from 300 to 10,000 tokens over 1,024 tokens, and at 100,000 over 128, greedy and sampled, with four and eight blocks.
- 2026-12-23 · The kernels of 02a, 02b and 02d are out of the code.
- 2026-12-23 · **Through the SDK, prediction head loaded**, commit 9096a73 with up to eight blocks against main at 19436cb. Every output token is equal at 9,313 tokens (1,024 outputs) and 97,452 (128), before and after reset. Time to first token in fresh ABBA pairs with equal predecessors: 288 ms less at 9,313 tokens (97 to 340, 4.4%, 8 of 8 pairs) and 247 ms less after reset (178 to 289). At 97,452 tokens 2.8 s less (2.6%, 2 of 2 pairs) and 2.1 s after reset.
- 2026-12-23 · **Peak memory from load to first token**, context 102,400, head loaded, physical footprint with mapped files, against llama.cpp with its own prediction:

  | Prompt | llama.cpp | 1 block | 2 | 4 | 8 |
  |---|---|---|---|---|---|
  | 9,313 | 13.87 GB | +0.31 GB | +0.66 GB | +0.84 GB | +0.88 GB |
  | 97,452 | 14.20 GB | +0.00 GB | +0.35 GB | +0.54 GB | +0.81 GB |

  The footprint alone leaves out the 9.8 GB of weights that llama.cpp maps from its file. The peaks are from two runs at the shorter prompt and one at the longer. A later check found that llama.cpp holds 149 MB less of its file after a run of another program than after one of its own. The runs at 9,313 tokens were in the first state and the one at 97,452 in the second. In the first state llama.cpp peaks at 14.05 GB there, so 0.15 GB more separates LWIE from it.
- 2026-12-23 · **The count follows the memory allowance** of 1 GB above llama.cpp. Eight blocks would pass it near 17,000 tokens, and at 10,000 once the prefix copies of issue 30 add 0.16 GB. **Estimate.** The engine shares between four blocks, and between eight from 90,000 tokens on.
- 2026-12-23 · The device checks of the prompt path pass, except five that fail equally on main: `fused_up_reuses_full_block_input_without_changing_prefill`, `fused_ffn_rms_writes_exact_half_input_for_full_blocks`, `compact_prefill_reuses_workspace_without_changing_live_state`, `dedicated_four_row_prefill_preserves_pair_readiness_carry_and_tails`, and `blocked_prefill_feeds_the_head_without_changing_the_trunk` at an added length of 2,900.
- 2026-12-24 · Staging that remains with shared expansions, measured for issue #29 at 9ebc85d with the head and prefix copies off: 16.2% of the summed stage times at 300 tokens, 8.4% at 1,000 and 5.1% at 10,000 ([results](../../modules/splash/baseline.md#results-on-the-m5-pro)). The three lengths leave room for a further variant, and prompts of one block leave the most.
- 2026-12-30 · **Eight blocks from 10,000 to 50,000 tokens**, with the prediction head loaded ([figures](https://github.com/ddonofrio/lwie/issues/264#issuecomment-8206425112), [review](https://github.com/ddonofrio/lwie/issues/264#issuecomment-8206568111)). A prompt of 10,000 tokens takes 80.7 ms less than with three blocks (1.1%) and one of 50,000 takes 210.9 ms less than with four (0.5%), with equal bits. In contexts just above the prompt the peak rises by 129 and 271 MB. The limit of 23 December is older than [MEM-02](mem-02.md): the work space now lies in the free end of the caches, and by the plan eight blocks take nothing beside them in the default context. The engine selects eight in this range unless the head and three prefix copies are loaded, the prompt would run in stretches, or the memory is short.
- **Missing.** Why the first split visit of a prompt takes longer than the unprofiled one: 242% at 300 tokens, 192% at 1,000 and 8% at 10,000. The figures above come from second visits.

## Variant 02c, expansion that overlaps the preceding product

**Mechanism.** The FP16 route expands a tensor, waits, multiplies and waits again. The next tensor is known, because every block runs the same sequence. 02c expands it into a second half of the staging buffer while the current product runs. The product leaves most of the memory bandwidth free, so the expansion should cost little there. The products read the same FP16 bytes, so outputs must be bit-equal.

**Prediction.** Prompt time falls 5% to 11% at 10K, with 11.9% as the ceiling. **Cost.** 100,663,296 more bytes of staging. **Falsifier.** The overlapped pair takes as long as the product plus the expansion, or any output or live state differs. **Competing explanation.** Both dispatches compete for the same shader cores, and the overlap only moves the time.

## Variant 02d, expansion inside the product's threadgroups

**Mechanism.** Every threadgroup of the product also expands an equal share of the next tensor. A core then holds groups that wait for the matrix units and groups that move weights, which two separate dispatches do not achieve. The share runs before the product or between the product and its store. Outputs and expanded bytes must be bit-equal.

**Prediction.** The fused dispatch takes less than the product plus 60% of a separate expansion in blocks of 1,024 and 2,048. **Falsifier.** It saves less than 40% of the expansion in both orders. The ceiling for the prompt stays at 11.9%.

## Variant 02e, one expansion for several blocks

**Mechanism.** Every block of a prompt expands the same tensors in the same order. The encoder records neighbouring blocks, each with a workspace of its own, and interleaves them: one expansion, then the work of every block up to the next expansion, in prompt order. A block finds the caches and recurrent state of the block before it already written, because both reach that point of a layer in the same interval. Kernels, operands and widths stay as they are, so outputs and state must be bit-equal. The partial last block and the padded last tile join too, so a 3,000-token prompt drops from two or three expansions of each tensor to one or two.

**Prediction.** Expansions take 11.6% to 11.9% of a 10,000-token prompt in blocks of 2,048. Two blocks per expansion save 40% to 50% of that, near 5%, for about 350 MB more memory while the prompt runs. **Falsifier.** The saving at 10,000 tokens stays below 2%, or an output or state byte differs. Blocks of 4,096 positions halve the expansions too, for similar memory, but leave the kernels made for 2,048, so they run as a control.

## Why the other variants stop here

- **02b** rounds activations, and that changes tokens whatever the kernel. A product of FP16 activations and the int8 codes would avoid the rounding and the expansion. It is untried.
- **02a, 02d and that product** can now remove only what sharing leaves. With eight blocks per expansion, a prompt of 100,000 tokens expands each tensor 7 times instead of 50. At about 75 ms per round that is near 0.5 s of 97 s. **Estimate.** Prompts under about 500 tokens run as one block and still pay one full round, 16% of a 300-token prompt. That is where a further variant could gain.
- **More than eight blocks** save under 0.3 s at 100,000 tokens and cost 64 MB each. **Estimate.**

## Next step

The peak of eight blocks in the default context, which is computed and not measured, and their time at 100,000 tokens with the head ([issue #264](https://github.com/ddonofrio/lwie/issues/264)). They place the upper end of the range.

Nothing else is required. The selection of four or eight blocks combines settings that were measured one by one. The final benchmark report ([issue 57](https://github.com/ddonofrio/lwie/issues/57)) measures it as served.
