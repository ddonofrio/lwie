# Where LWIE spends a request

[Back to the Splash study](README.md)

These figures bound every candidate. They combine tensor shapes from the [binder](../apple-m5-pro/qwen3.5/compute/src/qwen35.rs) with timings from the [v0.0.1 report](../../benchmarks/results/omnicoder-m5-pro-v2/report.md). The device was an M5 Pro with a 16-core GPU and 24 GiB. Apple states up to 307 GB/s of memory bandwidth for M5 Pro ([announcement](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/)).

**All derived values are estimates.** Confirm each with `LWIE_STEP_PROFILE=stages` or `LWIE_PREFILL_PROFILE=stages` ([profile modes](../apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs)) before relying on it.

## Bytes one token reads

Q8_0 stores 34 bytes per 32 weights.

| Group | Tensors per layer | Weights per layer | Layers | Weights |
| --- | --- | ---: | ---: | ---: |
| Feed-forward | gate and up 12,288 × 4,096, down 4,096 × 12,288 | 150,994,944 | 32 | 4,831,838,208 |
| Recurrent mixer | qkv 8,192 × 4,096, gate and out 4,096 × 4,096, alpha and beta 32 × 4,096 | 67,371,008 | 24 | 1,616,904,192 |
| Attention mixer | q 8,192 × 4,096, k and v 1,024 × 4,096, out 4,096 × 4,096 | 58,720,256 | 8 | 469,762,048 |
| **Trunk** | | | | **6,918,504,448** |
| Output head | 248,320 × 4,096 | | | 1,017,118,720 |

The trunk is 7.35 GB packed. The output head is 1.08 GB. Exact vocabulary selection reads its 18-byte high planes first, 0.57 GB, and then the possible winners. A plain decode step therefore reads about 7.9 GB of weights.

Each attention layer stores a key and a value of 1,024 FP16 elements per position. Eight layers hold 32,768 bytes per position, 3.3 GB at 100K.

## Generation

| Measurement, first use | Value | Derived |
| --- | ---: | --- |
| Plain generation at 10K | 32.732 s for 1,023 intervals | 32.0 ms per token, 31.25 tokens/s |
| Plain generation at 100K | 45.007 s | 44.0 ms per token |
| Plain generation at 110K | 22.04 tokens/s | 45.4 ms per token |
| MTP generation at 10K | 11.542 s | 11.3 ms per token, 88.6 tokens/s |
| MTP generation at 110K | 69.98 tokens/s | 14.3 ms per token |

**Weights.** At 10K the cache holds 0.33 GB, about 1.2 ms of reading. The remaining 30.8 ms read 7.9 GB, about 257 GB/s. That is 84% of the stated device bandwidth. A perfect weight reader gains at most 19%, and the GPU shares the bus with nothing else at that point.

**Cache.** From 10K to 110K each token costs 13.4 ms more and reads 3.3 GB more. The cache reader moves about 245 GB/s.

**Consequence.** Plain decode is a memory-bandwidth problem. A technique speeds it up only if a token reads fewer bytes, or if one pass over the bytes serves several tokens. The [pass costs](../apple-m5-pro/qwen3.5/compute/src/speculate.rs) agree: a pass that verifies four positions costs 1.13 plain steps, and eight cost 1.60. The measured MTP ratio of 2.8× at 10K follows from that.

## Prompt processing

| Measurement, first use | Value | Derived |
| --- | ---: | --- |
| First token at 10K | 7.451 s | 1,342 prompt tokens/s |
| First token at 100K | 111.222 s | 899 prompt tokens/s |

One prompt position needs 6.92 × 10⁹ multiply-adds in the trunk, 13.8 GFLOP. At 1,342 tokens/s the device delivers 18.6 TFLOP/s of matrix products, including the CPU share of the [hybrid split](../apple-m5-pro/qwen3.5/compute/src/native_hybrid.rs).

Prompt work is bounded by arithmetic and by operand traffic inside the product, since every weight serves 1,024 or 2,048 positions. The [prefill note](prefill.md) sizes the staging traffic against that.

## The first three measurements

Run these on the M5 Pro before any candidate. They cost minutes and decide two verdicts.

1. **Decode stages.** Run a 10K greedy request with `LWIE_STEP_PROFILE=alternate`. For each `multiply_<rows>x<columns>` stage divide the packed bytes by the stage time. Report GB/s per projection family. This decides [SPLASH-07](weight-layout.md).
2. **Prompt stages.** Run a 10K prompt with `LWIE_PREFILL_PROFILE=stages`. Report the shares of `stage_weights_*`, `stage_inputs_*` and `multiply_*`. This sizes [SPLASH-02a](prefill.md).
3. **Product rate.** Time one `matmul2d` kernel over synthetic operands in FP16 and in int8 at the feed-forward shapes. Report multiply-adds per second for both. This decides [SPLASH-02b](prefill.md).

The profile modes add command boundaries, so use them for shares and use the unprofiled request for totals.
