# SPLASH-07 · GPU-ordered weights

> **Speeds on this page are provisional.** [Why](../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the Splash study](README.md)

**Verdict: open, kernel shapes first.** The [measurement](baseline.md#results-on-the-m5-pro) bounds the gain at 1.4% to 1.6% of the projections of a plain step and 2.5% to 2.9% in passes of 2 and 4 positions. In a pass of 4 the tiled feed-forward down tensor reads no faster than the tensors in GGUF order, so the order alone does not explain the gap.

## What Splash does

Splash repacks every quantized tensor at load into a container it calls MDGG0001 ([`QuantFormat.h`][quant], [internals, weight loading][loading]).

- **Tiles of 64 rows.** The file order is `[rows / 64][groups][64][plane bytes]`. All 64 rows of one input group sit together, so a threadgroup that owns 64 outputs reads one contiguous run per group.
- **Planes.** Codes and per-group metadata live in separate planes. For Q8_0, plane 0 holds 32 code bytes per group and the metadata plane holds the 2-byte scale.
- **Lane-owned order.** Within a group the elements are permuted so that each SIMD lane loads the codes it multiplies with one aligned read. The slot of element `e` in a 32-element group is `8 * ((e >> 2) & 3) + 4 * (e >> 4) + (e & 3)`.
- **One container, several tiles.** A column tile serves one or two rows, a matrix tile feeds `matmul2d`, and a prefill tile serves prompt blocks. All read the same bytes.

## What LWIE does

LWIE keeps GGUF order unless a layout feature repacks a tensor at load ([`native_model.rs`](../apple-m5-pro/qwen3.5/compute/src/native_model.rs), [`weights.rs`](../apple-m5-pro/qwen3.5/compute/src/weights.rs)).

| Tensor family | Share of trunk weights | Layout in the device buffer | Decode kernel |
| --- | ---: | --- | --- |
| Feed-forward gate and up | 46.6% | Scale plane and code plane, split per tensor | [`ffn_gate_up.metal`](../apple-m5-pro/qwen3.5/compute/src/ffn_gate_up.metal) |
| Feed-forward down | 23.3% | Tiles of 4 rows | [`ffn_down_tile.metal`](../apple-m5-pro/qwen3.5/compute/src/ffn_down_tile.metal) |
| Recurrent and attention projections | 30.2% | GGUF blocks of 34 bytes, scale then 32 codes | [`q8_matvec.metal`](../apple-m5-pro/qwen3.5/compute/src/q8_matvec.metal) |
| Output head | separate | High and low planes for [exact selection](../apple-m5-pro/qwen3.5/compute/src/vocab_prune.rs) | [`vocab_prune.metal`](../apple-m5-pro/qwen3.5/compute/src/vocab_prune.metal) |

The speculative passes read the same buffers through four layouts in [`spec_q8.metal`](../apple-m5-pro/qwen3.5/compute/src/spec_q8.metal): row blocks, down tiles, gate and up planes, and the head.

So 70% of the trunk already has a GPU-specific layout. The candidate is the remaining 30%: 2.09 × 10⁹ weights, 2.2 GB per token, read as interleaved 34-byte blocks where the 2-byte scale leaves every code run misaligned by two bytes.

## Why the gain is bounded

A layout changes the order of bytes. It leaves their count unchanged. The [baseline](baseline.md#generation) estimates that a plain step reads 7.9 GB at about 257 GB/s on a device that states 307 GB/s. If every family reached the device limit, a token would cost 25.7 ms instead of 30.8 ms, a ceiling of 19%. The 30% that keeps GGUF order can contribute at most its share of that ceiling, about 6% of a token, and only when those projections read slower than the others today.

Both figures are estimates from before the run. [Measured](baseline.md#results-on-the-m5-pro), the interleaved families read 278 to 280 GB/s in a plain step against 296 for the fastest layout, and the bound falls to 1.4% to 1.6%.

## Hypothesis record

| Field | Content |
| --- | --- |
| ID | SPLASH-07 |
| Observation | Recurrent and attention projections read 34-byte interleaved blocks. Feed-forward tensors and the head read planes. Evidence: load loop in `native_model.rs`. They read at 94% to 95% of the faster feed-forward layout in a plain step. |
| Mechanism | Separating scales from codes aligns each 32-byte code run to the loader, so one `simdgroup` iteration issues aligned vector loads. Competing explanation: the memory bus is saturated either way and the order has no effect. |
| Prediction | If the interleaved families read below 95% of the faster feed-forward layout at some pass width, repacking brings them to the feed-forward rate. Minimum useful effect: 1.0% of plain generation time at 10K. Cost ceiling: zero additional bytes at rest, load time within 2%. |
| Control | Same revision with the repack feature off, clean build directory, same model file. |
| Inputs | The 10K code prompt of the v0.0.1 report, greedy, 1,024 output tokens, plain and MTP. |
| Invariants | Token IDs equal in greedy mode. Same reduction order per row, so logits are bit-equal. Resident memory unchanged. |
| Falsifier | The interleaved families read within 5% of the faster feed-forward layout at every pass width. Then the mechanism has nothing to recover. |
| Measurement | Read rate of each family in one command buffer, checked against `LWIE_STEP_PROFILE=alternate`, under the [rules fixed before the run](baseline.md#decision-rules-fixed-before-the-run). Then eight matched rounds of unprofiled generation. |
| Decision | Analysis stage. The spread criterion failed, so the rules gave no verdict and the question stays open. Sweep kernel shapes at 2 and 4 positions first. Repack only if a gap remains, or when a 4-bit format arrives with a Qwen4 module, where planes are required. |

## Implementation plan if the measurement opens it

1. Add a layout feature `q8-planes` beside `split-ffn` in the [compute manifest](../apple-m5-pro/qwen3.5/compute/Cargo.toml). Reuse `split_q8_planes` from `weights.rs` for the load path. It already produces a scale plane and a code plane.
2. Add a `lwie_q8_matvec_planes` kernel that takes two buffers. Keep the row-major order and the reduction order of `lwie_q8_matvec`, so the scalar reference in [`q8.rs`](../apple-m5-pro/qwen3.5/compute/src/q8.rs) stays the oracle.
3. Add a fifth layout to `spec_q8.metal` for verification passes, or route the planes through the existing gate and up layout, which already reads split planes.
4. Extend the prefill expansion in [`prefill_half.metal`](../apple-m5-pro/qwen3.5/compute/src/prefill_half.metal) to read planes. Check the hybrid CPU reader in [`native_hybrid.rs`](../apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs), which reads the same buffer.
5. Tests: scalar reference equality on a matrix with a partial last tile, then the integrated greedy fixture.

Adopt the Splash lane permutation only together with a `matmul2d` matrix tile, where the cooperative tensor fixes which lane owns which element. For the per-row dot product the plain plane order is already lane-contiguous. The [prefill note](prefill.md#lane-ownership) gives the lane map.

[quant]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/metal/abi/QuantFormat.h
[loading]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/internals.md#weight-loading
