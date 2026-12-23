# Prototype prompt products that read packed weights

[Issue 28](https://github.com/ddonofrio/lwie/issues/28) asks for prompt products that read Q8_0 weights without the staged FP16 matrix, first with exact FP16 values and then with int8 operands. This change adds both for the feed-forward projections, behind an explicit choice. The default prompt path is unchanged and compiles none of the new kernels.

The [packed kernels](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_packed.metal) expand weights in threadgroup memory. The [int8 kernels](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_int8.metal) code the activations and read the weights in place where their layout allows it. `set_prefill_operands` selects them. The [study note](../../modules/splash/prefill.md#what-the-prototype-changed) lists where the prototype departs from the plan, and [SPLASH-02](../investigations/splash-02.md) records the stage.

macOS CI compiles the kernels: its first run rejected `char` operands, because the tensor operations accept `int8_t` only. The second rejected a helper that took result tensors by value, because they cannot be copied. The third compiled the source and passed, but its GPU could not build the pipelines, so the scalar comparison was skipped and is the first step on the M5 Pro. The work ran in a cloud checkout on Linux, where the Apple code was type-checked and Metal is unavailable. The [checks](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill_operands_check.rs) compare the kernels with the [scalar reference](2026-12-23-int8-operand-reference.md) wherever the device offers the tensor operations.

The peer review found no defect in the kernels and asked for a stricter measuring protocol, which the check and the [compute guide](../../modules/apple-m5-pro/qwen3.5/compute/DEVELOPMENT.md#compare-prompt-operands) now follow.

The multi-token prediction work ([issue 27](https://github.com/ddonofrio/lwie/issues/27)) reported two lessons that the protocol adopts: compare sampled outputs of about 1,000 tokens at 10K, and time prompts in processes that generate no long text, each after the same untimed run.

The first run on the M5 Pro failed in the test itself: it read an FP16 NaN with the decoder of weight scales, which covers finite values only. With a complete decoder in the test, both kernels match the scalar references in the three layouts.

The first product rates refuted both kernels in wide blocks: decoding inside the product repeats the expansion, and the int8 kernel is several times slower than FP16. They also showed that weight staging is worth about 12% of a 10K prompt. A third choice, `Ahead`, therefore keeps the staged matrix and expands the next tensor while the current product runs. It needs 100 MB more of staging memory.

Int8 operands then changed tokens in three of ten output comparisons, so they are out whatever their speed. Overlapping two dispatches saved nothing. Expanding a share of the next tensor in every threadgroup of the product gained 3% to 8% in one of two shapes. Letting neighbouring blocks share one expansion of each tensor saves about 75 ms for every round of expansions avoided, 3% to 13% from 500 to 10,000 tokens, with bit-equal outputs.

The module had two load options for the first kernels. They are gone, because those kernels lost on the device.

Open work: every measurement on the Apple M5 Pro. The product rates come first because they can refute the int8 variant without a model. Output equality on the greedy and sampled fixtures then decides the scope, length by length: a choice that wins only at some prompt lengths is selected there.
