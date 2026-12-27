# SPLASH-03 · 8-bit K/V cache

> **Speeds on this page are provisional.** [Why](../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the Splash study](README.md)

**Verdict: open for long contexts.** Reading the cache takes 4.4% of a plain step at 10K, 18.1% at 50K and 30.6% at 100K ([measured](baseline.md#results-on-the-m5-pro)), and int8 can return at most half of it. It changes attention scores, so equal output decides. The memory it saves also matters when several long sequences must share 24 GiB, or with a Qwen4 module, whose keys and values were trained for a 4-bit cache.

## What Splash does

Splash stores keys and values as int8 by default ([server, KV cache precision][kvdoc], [`kv_q4.h`][kvq4], [`kv_nvfp4.h`][nvfp4]).

- **INT8.** One scale per stored row and head, `max |x| / 127`. For a Qwen4 layer that is 1,040 bytes per token against 2,048 for BF16.
- **NVFP4.** 4-bit codes with shared scales, 576 bytes per token and layer for Qwen4. Splash enables it only for models trained with it.
- **INT8 queries.** At long history the query is quantized too, so the score kernel runs an integer dot product.
- **Recurrent states.** Cached states of the recurrent layers can be stored as int8 ([server, state precision][statedoc]). This affects stored checkpoints and leaves the live state in full precision.

## What LWIE does

Eight attention layers store FP16 keys and values, 4 heads × 256 elements each, 32,768 bytes per position ([`attention_fp16.metal`](../apple-m5-pro/qwen3.5/compute/src/attention_fp16.metal), [`attention.rs`](../apple-m5-pro/qwen3.5/compute/src/attention.rs)). The `kv-shared` feature lets the sequences of a request share prefix pages.

## Bound

The [baseline](baseline.md#generation) estimates the cache reader at about 245 GB/s, near the device limit. Halving the bytes halves that time at best.

| Context | Cache bytes | Cache time per token, estimate | Share of a plain token | Ceiling with int8 |
| ---: | ---: | ---: | ---: | ---: |
| 10K | 0.33 GB | 1.2 ms | 4% | 2% |
| 110K | 3.6 GB | 14.6 ms | 32% | 16% |

Memory at 110K falls from 3.6 GB to 1.8 GB, plus 8 scale bytes per position and layer.

Under MTP a verification pass reads the cache once for up to eight positions, so the cache share of an MTP token is smaller than of a plain token. That lowers the ceiling further on the path that matters most.

The [measurement](baseline.md#results-on-the-m5-pro) confirms the size: 1.38 ms at 10K, 6.59 ms at 50K and 13.14 ms at 100K, at 238 to 249 GB/s.

## Hypothesis record

| Field | Content |
| --- | --- |
| ID | SPLASH-03 |
| Observation | Plain generation slows from 32.0 ms to 45.4 ms per token between 10K and 110K. The difference tracks 3.3 GB of extra cache reads. |
| Mechanism | Int8 rows halve the bytes the score and value kernels read. Competing explanation: the attention kernels are bounded by the per-position arithmetic and reduction, so fewer bytes give no time back. |
| Prediction | Plain generation at 110K gains 8% to 15%. At 10K under 2%. Minimum useful effect: 5% at 100K. |
| Control | Same revision with `kv-fp16`, same prompts. |
| Inputs | 10K, 50K and 100K code prompts, greedy and the profile sampler, 1,024 output tokens. |
| Invariants | Attention scores change in value. Required by the [research rule](../research.md): token IDs and delivered bytes equal to the FP16 cache on every fixture, greedy and sampled with a fixed seed. The layout enters only for the cases where that holds. Weights and recurrent state stay exact. |
| Falsifier | `LWIE_STEP_PROFILE=stages` at 100K shows attention stages under 10% of a token, which refutes the gain for plain steps up to that length only, or a synthetic int8 score kernel reads no faster than the FP16 one. |
| Measurement | Stage shares at 100K first. Then eight matched rounds at 100K. |
| Decision | Analysis stage. The share passes 10% from about 25,000 tokens, by interpolation, so the first falsifier fails there. Next, time a synthetic int8 score kernel against the FP16 one and measure the share in passes that draft. |

## Implementation notes for a later change

1. **Scalar codec, CPU only.** `encode(row: &[f32; 256]) -> (scale, [i8; 256])` with `scale = max |x| / 127` and round to nearest even, and the matching decode. Unit tests cover zero rows, a single large element and non-finite input.
2. **Store.** Quantize once at write time in the kernel that commits K/V after a step and after a prompt block. A stored row never changes, so quantization error stays fixed per position.
3. **Score kernel.** Keep the query in FP16 first: `score = scale_k * Σ q * k_int8`. Add the int8 query only after measuring.
4. **Value kernel.** `out += p * scale_v * v_int8`. Fold `p * scale_v` per position before the inner loop.
5. **Sharing.** `kv-shared` pages keep working, since a page holds rows and scales of whole positions.
6. Add the layout as a feature `kv-int8` beside `kv-fp16` in the [compute manifest](../apple-m5-pro/qwen3.5/compute/Cargo.toml). The module default changes only with evidence under [performance by default](../DEVELOPMENT.md).

[kvdoc]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/server.md#kv-cache-precision
[statedoc]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/docs/server.md#state-precision
[kvq4]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/metal/kernels/common/kv_q4.h
[nvfp4]: https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/metal/kernels/common/kv_nvfp4.h
