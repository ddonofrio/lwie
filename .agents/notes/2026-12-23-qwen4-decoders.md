# Add scalar decoders for the Qwen4 tensor formats

[Issue #47](https://github.com/ddonofrio/lwie/issues/47) asked for an independent scalar calculation of the stored Qwen4 weights, to compare later kernels with. [The decoders](../../modules/apple-m5-pro/qwen4/compute/src/decode.rs) turn F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS and IQ4_NL blocks into f32. Their header documents each block layout and size.

The reference is `dequantize_row_*` in llama.cpp's `ggml-quants.c` at `7b923e60af99239b876f33c192b736623ab573cf`, the revision that the [benchmarks](../../benchmarks/README.md) already pin. The [notices](../../modules/apple-m5-pro/qwen4/compute/THIRD_PARTY_NOTICES.md) carry its MIT text.

## Fixtures

[The generator](../../modules/apple-m5-pro/qwen4/compute/tests/fixtures/decode/generate.c) calls the pinned decoders and writes the stored blocks and their values. The quantized formats cover a zero block, random blocks and eight extreme finite scales. Q4_K, Q5_K, Q6_K and IQ4_XS add the limits of every sub-block. All 65,536 F16 and BF16 patterns are checked through a digest. A reference built with fused multiply-add wrote identical files, because every product is exact in f32.

The decoders report a non-finite block scale as an error, as the [Q8_0 reference](../../modules/apple-m5-pro/qwen3.5/compute/src/q8.rs) of Qwen3.5 does.

## Row access

A row is a whole number of blocks and rows are contiguous, so an offset alone locates an expert `e`.

| Rows | Offset in the tensor | Length |
| --- | ---: | ---: |
| Expert `e` of a 2048 × 512 × 256 IQ4_XS tensor (gate, up) | `e` × 557,056 | 557,056 |
| Expert `e` of a 512 × 2048 × 256 Q4_K tensor (down) | `e` × 589,824 | 589,824 |
| Row `r` of `per_layer_token_embd.weight`, 128 IQ4_NL values | `r` × 72 | 72 |

The three expert parts add up to 1,703,936 bytes, the figure in [issue #41](https://github.com/ddonofrio/lwie/issues/41). A decode can also start and end inside a block.

## Validation and open work

The [seven tests](../../modules/apple-m5-pro/qwen4/compute/tests/decode.rs) pass on Linux in a scratch crate that holds the module, in debug and release. [Issue #46](https://github.com/ddonofrio/lwie/issues/46) creates the compute crate. Then these remain: declare the module in the library, run the tests in CI on Linux and macOS, and move the block table to the compute README. The version became 0.5.2-alpha, a patch, since the library does not expose the decoders yet. No device run applies, since no execution path calls the decoders.
