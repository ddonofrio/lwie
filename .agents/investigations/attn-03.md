# ATTN-03 · Read the K/V caches once for all the rows of a pass, with the same bits

**Status.** Rejected · **Stage.** Device test · **Scope.** Qwen3.5 on Apple M5 Pro, passes of 2 to 8 rows of one sequence · **Opened.** 2026-12-29

## Reason

Issue [#63](https://github.com/ddonofrio/lwie/issues/63): with the prediction head at a fixed depth of four, 0.5.0-alpha generated 56.58 tokens/s at 100,000 tokens and 0.0.1 generated 72.32. It follows [SPLASH-04](splash-04.md), which left the matrix reader of [ATTN-02](attn-02.md) out of sessions with a head because it rounds queries to FP16, and named an exact reader as a lead.

## Explanation

The split reader launches one threadgroup for each row, chunk and K/V head, so a pass of five rows requests the same keys and values five times. The joint reader launches one for each chunk and K/V head. A group loads its keys into registers once, scores every row against them, and loads each value once for the accumulators of every row. Each (row, head) keeps the split reader's floating-point operations in their order and writes the same partial to the same place. The split merge follows unchanged.

**Prediction, by calculation and not measured.** The engine's cost table puts five rows at 100,000 tokens at 34 ms with the split reader and 15 with the matrix one. The joint reader cannot save the arithmetic of the further rows: 65,536 multiply-adds for each position and row over the eight attention layers. If all of it hides behind the memory reads, five rows cost about 15 ms. If none does, at about 2.6 T multiply-adds a second, a rate assumed for this GPU, they cost up to about 25. A cycle takes about 74 ms, so generation with MTP would gain between 14% and 34% at 100,000 tokens.

**It is refuted** if a bit differs, or if a pass of five rows at 100,000 tokens gains no more than the range of equal runs. In the first case the cause is found before anything else. In the second the form is discarded only after a look at register spills and at fewer rows for each group.

## Evidence

- Code: [attention_rows.metal](https://github.com/ddonofrio/lwie/blob/95430c05/modules/apple-m5-pro/qwen3.5/compute/src/attention_rows.metal), `ChunkedReader::Joint` in [attention_dispatch.rs](https://github.com/ddonofrio/lwie/blob/95430c05/modules/apple-m5-pro/qwen3.5/compute/src/attention_dispatch.rs)
- Checks: the last part of [attention_chunked_metal.swift](https://github.com/ddonofrio/lwie/blob/95430c05/modules/apple-m5-pro/qwen3.5/compute/tests/attention_chunked_metal.swift) compares each row with its launch alone. `attention_rows_bits_and_pass_times` in [attention_rows_check.rs](https://github.com/ddonofrio/lwie/blob/95430c05/modules/apple-m5-pro/qwen3.5/compute/src/attention_rows_check.rs) compares and times whole passes.
- Logic, off the device: both kernels compiled as C++ with 128 emulated threads gave equal partials, bit for bit, in 63 cases of 2 to 8 rows from 64 to 632 positions. Slots after the last row held NaN and none reached a partial. This says nothing about the Metal compiler or about time.
- Bits, on the Mac mini with M5 Pro at `ed10b447`: the Swift check passed. In 49 cases of 2 to 8 rows, whose first row sees 65 positions or more, up to 6,100, of an FP16 cache, every row equals its launch alone bit for bit, and slots after its own position leave it unchanged.
- Whole passes on the Mac mini with M5 Pro on 2026-12-29, at `ccc3fe43`, ten processes on the [steady testbed](../../benchmarks/steady.md), all accepted at 1,620 MHz. The bits are equal in all 70 comparisons of 2 to 8 rows. Median milliseconds of a pass, the second process where there are two:

| Positions | Rows | Split | Joint | Matrix |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 5 | 34.64 | 34.84 | 34.81 |
| 10,000 | 2 | 33.89 | 34.54 | 33.43 |
| 10,000 | 5 | 37.74 | 38.27 | 36.08 |
| 50,000 | 2 | 40.67 | 43.29 | 38.59 |
| 50,000 | 5 | 51.17 | 52.73 | 42.09 |
| 100,000 | 2 | 49.26 | 54.36 | 44.82 |
| 100,000 | 4 | 62.38 | 65.34 | 46.38 |
| 100,000 | 5 | 68.76 | 71.62 | 49.63 |
| 100,000 | 8 | 98.49 | 113.01 | 64.08 |

**The falsifier occurred.** The joint reader loses at every length and width. A further row costs the split reader about 6.5 ms at 100,000 positions, close to 1 T multiply-adds a second. So the arithmetic in the SIMD groups sets the time, and one read less saves nothing. Fewer rows in a group cannot help either: two rows are the smallest group and lose 5 ms.

The cause of issue #63 is confirmed by the same runs. A pass of five rows at 100,000 positions takes 19.1 ms less with the matrix reader, 28%.

## History

- 2026-12-29 · Opened. Kernels, dispatch and checks written. `Auto` does not select the reader, so the dispatches and outputs of the served engine stay as they were. A load compiles five more pipelines, whose time is not measured.
- 2026-12-29 · The maintainer decided to merge the pending work first and measure afterwards. The code goes in with the reader off, and the choice to switch it on stays with the times.
- 2026-12-29 · The kernels compile on the M5 Pro and keep every bit in the Swift check.
- 2026-12-29 · Timed. Rejected.
- 2026-12-29 · [An independent review](https://github.com/ddonofrio/lwie/issues/63#issuecomment-8190711442) found the evidence sufficient. Register spills were not looked at, so the runs show that this kernel loses. An exact reader that streams its keys would be other code.
- 2026-12-29 · The reader, its kernels and their checks left the code. The links above go to the last commit that has them.

## Next step

None here. [ATTN-04](attn-04.md) takes the matrix reader back for sessions with a head, and [ATTN-05](attn-05.md) goes on with exact readers.
