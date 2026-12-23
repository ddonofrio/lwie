# SPLASH-02 · Prompt products that read packed weights

[Back to the Splash study](README.md)

Two candidates share one kernel family. **SPLASH-02a** decodes Q8_0 weights into GPU registers inside the matrix product. **SPLASH-02b** also hands the product int8 operands on both sides.

**Verdicts.** Adopt 02b as an experiment, after the product-rate measurement. It rounds activations, and the [research rule](../research.md) keeps an improvement only when it preserves outputs. So 02b enters for the cases where the measured outputs equal the FP16 path, and stays out for the rest. Build 02a as its first stage. It is exact and it is the kernel 02b extends.

## What LWIE does today

The FP16 prefill path ([`native_hybrid.rs`](../apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs), [`prefill_half.metal`](../apple-m5-pro/qwen3.5/compute/src/prefill_half.metal)) runs three stages per projection and block:

1. `stage_weights_MxK`: `lwie_prefill_half_weight` expands the Q8_0 tensor to an FP16 matrix in a device buffer. Each weight becomes `scale * code`, rounded to FP16.
2. `stage_inputs_MxK`: the block's activations are written as FP16.
3. `multiply_MxK`: an MPP `matmul2d` kernel multiplies the two FP16 buffers with FP32 accumulation.

A hybrid split sends 10% to 28% of the rows of selected projections to CPU BLAS. Blocks hold 1,024 or 2,048 positions.

**Staging traffic, estimate.** The expansion reads 1.0625 bytes and writes 2 bytes per weight. The product then reads 2 bytes per weight. That is 5.06 bytes of bus traffic per weight, 35 GB per block for the 6.92 × 10⁹ trunk weights. A product that reads packed bytes moves 7.35 GB. The difference is about 28 GB per block, about 0.1 s at the decode read rate. A 2,048-position block takes about 1.5 s at 1,342 tokens/s. The bound for 02a alone is therefore about 7% of prompt time, and less if the expansion already overlaps the product.

## What Splash does

### Register decode

The matrix tile ([`gguf_matrix_tile.h`][matrix], [internals, GGUF tiles][tiles]) asks the product for its right-hand cooperative tensor with `get_right_input_cooperative_tensor`, decodes packed codes straight into that tensor's elements, and runs `matmul2d` with a descriptor of 16 × 32 × 16 per threadgroup step. No FP16 weight buffer exists and no barrier separates decode from product.

### Lane ownership

A cooperative tensor assigns each element to one SIMD lane. The kernel must write the elements its own lane owns. Splash records the map per GPU family in [`matmul_lanes.h`][lanes]. For Apple10 and Apple11, the family of M5, a 16 × 16 tile is owned in runs of four with a stride of 16:

```text
at(lane) = ( ((lane >> 3) & 1) * 8 + (lane & 1) * 4,
             ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3) )
```

The first coordinate is the start of a run of four elements. The second is the row within the tile. **Unverified on LWIE's deployment target.** The map is an implementation detail of Metal Performance Primitives. Read it at start with a probe kernel that writes the lane index through the cooperative tensor, and select the map from the probe. Fail closed to the staged path when the probe returns an unknown map.

This is why Splash stores weights in lane-owned order: each lane then loads the 4 codes it owns from one address.

### Int8 operands

The int8 prefill tile ([`gguf_prefill_int8_tile.h`][int8tile], [`int8_activations.h`][int8act], [internals][int8doc]) uses the int8 variant of `matmul2d`. Splash reports twice the BF16 product rate on M5-class GPUs. It supports Q8_0 among its weight formats.

- **Weights stay exact.** Q8_0 codes are int8 already. The product reads them unchanged.
- **Activations are rounded.** For each group of 64 inputs of one position: `m = max |x|`, `q = clamp(rint(x * 127 / m), -127, 127)` with ties to even, scale `m / 127`. A group with `m ≤ 2^-100` becomes zeros. A non-finite input gives a NaN scale, so the fault reaches the output.
- **Fold.** The integer product gives `Σ q_a * q_w` per group of 32 weights, since Q8_0 scales cover 32 inputs and activation scales cover 64. The kernel accumulates `(s_a * d) * Σ` in FP32, where `d` is the weight scale.
- **Reported cost.** Splash documents a divergence from the exact path between 1e-3 and 2e-2 in KL per token, depending on format and model.

## Hypothesis records

| Field | SPLASH-02a · register decode | SPLASH-02b · int8 operands |
| --- | --- | --- |
| Observation | FP16 prefill stages every weight through a device buffer. Evidence: `half_staging_sizes` and the stage names in `native_hybrid.rs`. | Q8_0 codes are int8. Splash reports a 2× product rate for int8 on M5. LWIE delivers about 18.6 TFLOP/s in prompts ([baseline](baseline.md#prompt-processing)). |
| Mechanism | Decoding into the cooperative tensor removes 28 GB of traffic per block and one barrier per projection. Competing explanation: the expansion overlaps the product and costs nothing on the critical path. | The GPU multiplies int8 pairs at a higher rate than FP16 pairs. Competing explanation: prompt time is bounded by operand traffic or by the CPU share, so the product rate has no effect. |
| Prediction | Prompt time falls 2% to 7% at 10K. Minimum useful effect 1%. | Prompt tokens/s rise by at least 30% at 10K. Splash's 2× is the ceiling. |
| Control | Same revision with `prefill-fp16`, clean build directory, same model. | The 02a build. |
| Inputs | 10K and 100K code prompts of the v0.0.1 report, first use and after reset. | Same, plus the prose prompt and one long generation per profile sampler setting. |
| Invariants | **Bit-equal prompt outputs** against `prefill-fp16`. This holds only if the kernel rounds `scale * code` to FP16 before the product, as the staged path does. State the choice in the kernel and test it. | **Token IDs and delivered bytes equal to `prefill-fp16`** on every fixture, greedy and sampled with a fixed seed, for the full output. Stored K/V and recurrent state differ in value by construction. Record their largest deviation as a diagnostic. It carries no allowance. |
| Falsifier | `stage_weights_*` is under 2% of prompt time in the stage profile. | The synthetic product-rate measurement shows int8 under 1.3× FP16 at the feed-forward shapes, or a fixture's output differs in every tested scope. |
| Measurement | `LWIE_PREFILL_PROFILE=stages` for shares, then eight matched rounds of time to first token. | Synthetic `matmul2d` rate first. Then eight matched rounds and the divergence fixture. |
| Decision | Analysis stage. Adopt as the first stage of 02b. | Analysis stage. Adopt as an experiment. It becomes the default for the shapes and prompt lengths where the outputs stay equal and the time falls. A fixture with a different token keeps `prefill-fp16` for its case, and the record states the scope. |

## Implementation plan

Keep each step a separate reviewable change behind a compute feature. The default prefill stays `prefill-fp16` until the measurement shows equal outputs.

1. **Scalar references, CPU only. Done.** [`int8_operands.rs`](../apple-m5-pro/qwen3.5/compute/src/int8_operands.rs) holds activation quantization per the rule above and the Q8_0 int8 product with the two-level fold, with unit tests. They are the oracles for the kernels. No execution path calls them yet.
2. **Product-rate probe.** Add a check binary that times `matmul2d` in FP16 and int8 over synthetic buffers at 12,288 × 4,096 × 1,024 and 4,096 × 12,288 × 1,024. This is measurement 3 of the [baseline](baseline.md#the-first-three-measurements). Stop here if it falsifies 02b.
3. **Lane probe.** Add the start-up probe for the cooperative-tensor map.
4. **02a kernel.** `lwie_prefill_q8_matrix`: read the 34-byte blocks, or the planes where a layout feature provides them, write FP16 `scale * code` into the right-hand tensor, multiply. Feature `prefill-registers`. Remove the weight staging buffer from `half_staging_sizes` under the feature. Compare bit-for-bit with `prefill-fp16`.
5. **02b kernel.** Quantize the block's activations once per projection input into an int8 buffer and a scale buffer. One input feeds several projections, so quantize per distinct input. Run the int8 product and the fold. Feature `prefill-int8`.
6. **Hybrid split.** The CPU share reads FP32 activations through BLAS. Under 02b either give the CPU an int8 reference kernel, or set the CPU share to zero and measure. The split must produce the same values as the GPU rows, or block boundaries would show.
7. **Scope.** Start with the feed-forward projections, 70% of prompt arithmetic. Attention and recurrent inputs follow once the first measurement holds.

Speculative passes and plain decode keep their exact kernels. Int8 operands apply to prompt blocks only.

## What the prototype changed

The prototype covers the feed-forward projections in tiles of 64 positions. Reading the code changed four points of the plan above.

- **Choice at load, in one build.** `set_prefill_operands` and the module's `prefill` option select `fp16`, `fp16-packed` (02a) or `int8` (02b). One binary then serves every arm of a comparison, and CI compiles all of them. These choices replace the features `prefill-registers` and `prefill-int8`.
- **Weights read in place.** For 02b, Q8_0 blocks and split planes keep each 32-input weight block at a constant row stride, so the product reads the resident bytes through a strided tensor. The gate and up projections use split planes. The down projection uses tiles of four rows and gathers eight blocks at a time in threadgroup memory.
- **Threadgroup decode for 02a.** The kernel expands four blocks of 64 rows to FP16 in threadgroup memory. This works with any lane map and makes step 3 optional. Writing the cooperative tensor directly remains a follow-up if the barriers prove costly.
- **Bit equality of 02a is a measurement.** The staged product receives the full input width in one call. 02a feeds it 128 inputs at a time, and the FP32 accumulation order can differ. The product-rate check reports whether the results are bit-equal. If the products or the live state differ in any bit, 02a falls under the output rule of 02b.

02b codes the FP16 input that the staged route already prepares. Codes and scales use the weight staging buffer, which 02b leaves free, so memory stays equal. The gate and up projections share one coding in full blocks of 2,048. The GPU computes the whole feed-forward product in this route: the CPU share of step 6 belongs to the FP32 hybrid path.

## What the first device run showed

The [journal entry](../../.agents/investigations/splash-02.md) holds the figures. Decoding inside the product repeats the expansion for every 64 positions, and that costs more than the staging it removes in blocks wider than 64. Weight staging itself is a larger share of prompt time than estimated above. The next variant, 02c, keeps the staged matrix and expands it while the preceding product runs.

## Risks

- The int8 `matmul2d` variant and the cooperative tensor API need the Metal version that provides Metal Performance Primitives tensor operations. Confirm the deployment target in [the device code](../apple-m5-pro/qwen3.5/compute/src/metal.rs) before step 2.
- Rounded activations change the recurrent state that every later token reads. Measure divergence at the end of a 100K prompt as well as at 10K.
- A translated Splash kernel carries Apache-2.0 obligations. See the [license section](README.md#license).

[matrix]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/metal/kernels/common/gguf_matrix_tile.h
[lanes]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/metal/kernels/common/matmul_lanes.h
[int8tile]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/metal/kernels/common/gguf_prefill_int8_tile.h
[int8act]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/metal/kernels/common/int8_activations.h
[tiles]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/internals.md#gguf-tiles
[int8doc]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/internals.md#int8-activation-prefill
