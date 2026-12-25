# QWEN4-80 · Can the attention of a prompt run without stored scores, near the rate of the matrix units?

**Status.** Open · **Stage.** Prototype · **Scope.** Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows · **Opened.** 2026-12-25

## Reason

[Issue #177](https://github.com/ddonofrio/lwie/issues/177). Scores, weights and values take 174 ms of a prompt of 4,000 tokens and 2,203 of one of 32,000 ([QWEN4-75](qwen4-75.md)). Their products alone need 54 and 430 ms at the peak of the matrix units (arithmetic of the issue, 12.5 million million products a second).

## Explanation

| Field | Record |
| --- | --- |
| Observation | Three kernels write six bytes for each head and entry, and read them again. A SIMD group loads the keys of a page again for each row |
| Mechanism | A tile of 32 query heads, those of four rows, shares each load of a page. The scores stay in the registers of the matrix units, the weights of eight pages in the memory of the group, and the sums in the operands |
| Competing explanation | Past 2,051 tokens a chunk loads 43 GB of codes (arithmetic), 143 ms at 300 GB/s. If the caches do not serve them, only fewer loads help: joined lists, and values in runs of four tokens |
| Prediction | The whole history gains more than a third. Over lists, tiles of four rows beat tiles of one, because they load 910 blocks and not 2,048 |
| Control | The three present kernels, in the same process and in the order of a chunk |
| Inputs | `prompt_attention_time` with made keys at 2,048, 4,098 and 32,000 tokens. Then `long.txt` of [QWEN4-43](qwen4-43.md) |
| Invariants | A row sees the tokens that it saw. The sums differ by rounding, within the limits of the prompt tests |
| Falsifier | The kernels gain less than the spread between the first arm and its repetition |
| Decision | `Forms::ATTENTION_TILES` joins `Forms::BEST` for the histories where the whole prompt gains |

**Splash**, read at `4250b866`: a part of 32 rows, each SIMD group scores its own page and leaves FP16 weights in threadgroup memory, and a row takes a new reference only when a weight passes 2^15 (`runtime/metal/kernels/common/chunk_attention_tile.h`). Groups that run beside each other read one key head, because the 27B's attention took 76 ms in that order and 129 in the other. Four rows share a list, keys go straight into the operand, and values pass through threadgroup memory (`runtime/metal/kernels/common/sparse_chunk_tile.h`).

LWIE takes the tile, the FP16 weights and the rare new reference from it. The values of a list also go straight into the operand, and one kernel serves both histories.

## Forms

| Form | What it does | State |
| --- | --- | --- |
| Tiles of 4 rows over the whole history | No stored scores, one load of a page for four rows | Written |
| Tiles of 1, 2 and 4 rows over lists | The same over a row's own list, or over the joined ones of `pair_lists` and `four_lists` | Written |
| The same whose lanes load all codes (`LOADS`) | The whole history without the second copy of the first values in pages | Written |
| Keys held for 16 or 32 rows with the present kernels | The issue's first form | Not written: a tile of 32 heads already shares each load, and sums for more sets do not fit in the registers of a lane beside the running ones (arithmetic: 512 bytes) |
| Scores in FP16 with the present kernels | The issue's third form | Not written: only of use if tiles miss the limits of the tests |

## Evidence

- Code: [attention_tile.metal](../../modules/apple-m5-pro/qwen4/compute/src/prompt/attention_tile.metal), `Attention::with_tiles` in [attention.rs](../../modules/apple-m5-pro/qwen4/compute/src/prompt/attention.rs), and the switch `attention_tiles`, off
- In the emulation of the device, rows of a chunk differ from plain steps by an rms of 2.7e-3 over the whole history and 2.6e-3 over lists. The present kernels have 2.8e-3 and 1.7e-3, and the limit is 1e-2. Rows that take a new reference in most turns give the same figures
- There, the test of rows that choose their blocks passes with tiles over their own lists and over lists of four rows. Both leave 1 of 15 rows over the limit, as the present kernels do

## History

- 2026-12-25 · Opened before the first run, with the kernels proved in the emulation.

## Next step

Time the kernels alone on the Mac mini.
