# ATTN-03 · Read the K/V caches once for all the rows of a pass, with the same bits

**Status.** Open · **Stage.** Device test · **Scope.** Qwen3.5 on Apple M5 Pro, passes of 2 to 8 rows of one sequence · **Opened.** 2026-12-29

## Reason

Issue [#63](https://github.com/ddonofrio/lwie/issues/63): with the prediction head at a fixed depth of four, 0.5.0-alpha generated 56.58 tokens/s at 100,000 tokens and 0.0.1 generated 72.32. It follows [SPLASH-04](splash-04.md), which left the matrix reader of [ATTN-02](attn-02.md) out of sessions with a head because it rounds queries to FP16, and named an exact reader as a lead.

## Explanation

The split reader launches one threadgroup for each row, chunk and K/V head, so a pass of five rows requests the same keys and values five times. The joint reader launches one for each chunk and K/V head. A group loads its keys into registers once, scores every row against them, and loads each value once for the accumulators of every row. Each (row, head) keeps the split reader's floating-point operations in their order and writes the same partial to the same place. The split merge follows unchanged.

**Prediction, by calculation and not measured.** The engine's cost table puts five rows at 100,000 tokens at 34 ms with the split reader and 15 with the matrix one. The joint reader cannot save the arithmetic of the further rows: 65,536 multiply-adds for each position and row over the eight attention layers. If all of it hides behind the memory reads, five rows cost about 15 ms. If none does, at about 2.6 T multiply-adds a second, a rate assumed for this GPU, they cost up to about 25. A cycle takes about 74 ms, so generation with MTP would gain between 14% and 34% at 100,000 tokens.

**It is refuted** if a bit differs, or if a pass of five rows at 100,000 tokens gains no more than the range of equal runs. In the first case the cause is found before anything else. In the second the form is discarded only after a look at register spills and at fewer rows for each group.

## Evidence

- Code: [attention_rows.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_rows.metal), `ChunkedReader::Joint` in [attention_dispatch.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_dispatch.rs)
- Checks: the last part of [attention_chunked_metal.swift](../../modules/apple-m5-pro/qwen3.5/compute/tests/attention_chunked_metal.swift) compares each row with its launch alone. `attention_rows_bits_and_pass_times` in [attention_rows_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_rows_check.rs) compares and times whole passes.
- Logic, off the device: both kernels compiled as C++ with 128 emulated threads gave equal partials, bit for bit, in 63 cases of 2 to 8 rows from 64 to 632 positions. Slots after the last row held NaN and none reached a partial. This says nothing about the Metal compiler or about time.
- Bits, on the Mac mini with M5 Pro at `ed10b447`: the Swift check passed. In 49 cases of 2 to 8 rows, whose first row sees 65 positions or more, up to 6,100, of an FP16 cache, every row equals its launch alone bit for bit, and slots after its own position leave it unchanged.
- **Missing.** Whole passes in the engine, and every time.

## History

- 2026-12-29 · Opened. Kernels, dispatch and checks written. `Auto` does not select the reader, so the dispatches and outputs of the served engine stay as they were. A load compiles five more pipelines, whose time is not measured.
- 2026-12-29 · The maintainer decided to merge the pending work first and measure afterwards. The code goes in with the reader off, and the choice to switch it on stays with the times.
- 2026-12-29 · The kernels compile on the M5 Pro and keep every bit in the Swift check.

## Next step

Run the pass times at 10,000, 50,000 and 100,000 positions on the [steady testbed](../../benchmarks/steady.md). If the reader gains, select it from the length where it does, give it its own row in the cost tables of [speculate.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/speculate.rs), and compare whole replies of 1,024 tokens with plain steps.
