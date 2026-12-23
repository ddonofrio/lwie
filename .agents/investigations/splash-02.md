# SPLASH-02 · Read packed Q8_0 weights in prompt products

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen3.5 on Apple M5 Pro, FP16 prefill · **Opened.** 2026-12-23

## Reason

Raised by the Splash study [SPLASH-01](splash-01.md) for issue [#21](https://github.com/ddonofrio/lwie/issues/21).

## Explanation

FP16 prefill expands each Q8_0 tensor into a device buffer per block, about 28 GB of avoidable traffic per block by estimate. Splash decodes into the registers of the matrix product and reports twice the product rate with int8 operands on M5. Variant 02a is exact. Variant 02b rounds activations and enters only for cases whose token IDs and delivered bytes equal the FP16 path. The full experiment record is in the [study note](../../modules/splash/prefill.md).

## Evidence

- Record and plan: [Splash study, prefill.md](../../modules/splash/prefill.md)
- Code: [int8_operands.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/int8_operands.rs), the scalar reference for 02b with unit tests
- Kernels: [prefill_packed.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_packed.metal) for 02a and [prefill_int8.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_int8.metal) for 02b. Routing: `project_packed` in [native_hybrid.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs)
- Checks: [prefill_operands_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_operands_check.rs) holds the synthetic comparison with the scalar references, the product-rate measurement and the comparison on the loaded model
- Issue [#28](https://github.com/ddonofrio/lwie/issues/28)
- Raw data of the first M5 Pro run (commit 78318f7): `.build/int8-prefill-evidence` in the maintainer's checkout
- **Missing.** Prompt times of 02c, and the int8 output comparison.

## History

- 2026-12-23 · Opened from the Splash study with the record written before implementation.
- 2026-12-23 · Moved to Prototype. Both variants run for the feed-forward projections behind an explicit choice, and the default stays `prefill-fp16`. The recheck of the plan against the code changed four points, listed in the [study note](../../modules/splash/prefill.md#what-the-prototype-changed). Device measurements are pending.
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

## Variant 02c, expansion that overlaps the preceding product

**Mechanism.** The FP16 route expands a tensor, waits, multiplies and waits again. The next tensor is known, because every block runs the same sequence. 02c expands it into a second half of the staging buffer while the current product runs. The product leaves most of the memory bandwidth free, so the expansion should cost little there. The products read the same FP16 bytes, so outputs must be bit-equal.

**Prediction.** Prompt time falls 5% to 11% at 10K, with 11.9% as the ceiling. **Cost.** 100,663,296 more bytes of staging. **Falsifier.** The overlapped pair takes as long as the product plus the expansion, or any output or live state differs. **Competing explanation.** Both dispatches compete for the same shader cores, and the overlap only moves the time.

## Variant 02d, expansion inside the product's threadgroups

**Mechanism.** Every threadgroup of the product also expands an equal share of the next tensor. A core then holds groups that wait for the matrix units and groups that move weights, which two separate dispatches do not achieve. The share runs before the product or between the product and its store. Outputs and expanded bytes must be bit-equal.

**Prediction.** The fused dispatch takes less than the product plus 60% of a separate expansion in blocks of 1,024 and 2,048. **Falsifier.** It saves less than 40% of the expansion in both orders. The ceiling for the prompt stays at 11.9%.

## Variant 02e, one expansion for several blocks

**Mechanism.** Every block of a prompt expands the same tensors in the same order. The encoder records neighbouring blocks, each with a workspace of its own, and interleaves them: one expansion, then the work of every block up to the next expansion, in prompt order. A block finds the caches and recurrent state of the block before it already written, because both reach that point of a layer in the same interval. Kernels, operands and widths stay as they are, so outputs and state must be bit-equal. The partial last block and the padded last tile join too, so a 3,000-token prompt drops from two or three expansions of each tensor to one or two.

**Prediction.** Expansions take 11.6% to 11.9% of a 10,000-token prompt in blocks of 2,048. Two blocks per expansion save 40% to 50% of that, near 5%, for about 350 MB more memory while the prompt runs. **Falsifier.** The saving at 10,000 tokens stays below 2%, or an output or state byte differs. Blocks of 4,096 positions halve the expansions too, for similar memory, but leave the kernels made for 2,048, so they run as a control.

## Next step

Run the steps of the [compute guide](../../modules/apple-m5-pro/qwen3.5/compute/DEVELOPMENT.md#compare-prompt-operands) in order on the idle M5 Pro. Repeat a winning choice through the SDK.

**02a.** Bit equality is required. If the device shows any different bit, 02a falls under the output rule of 02b.

**Decision rule.** The maintainer settled the scope: whatever improves under [the research rules](../../modules/research.md) is on by default, and whatever wins only at some prompt lengths is selected at those lengths. Int8 changes values by construction, so its equality is claimed for the fixtures tested and no further. Weight staging under 2% of prompt time refutes 02a, and int8 under 1.3× FP16 refutes the present 02b kernels. Before 02b is rejected as an idea, this entry must show which better kernel or operand arrangement was considered and why it would not win either.
