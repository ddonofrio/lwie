# QWEN4-84 · Can the attention of a prompt run without stored scores, near the rate of the matrix units?

**Status.** Confirmed · **Stage.** Device test · **Scope.** Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, chunks of 2,048 rows · **Opened.** 2026-12-25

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
| Tiles of 4 rows over the whole history | No stored scores, one load of a page for four rows | On by default |
| Tiles of 1, 2 and 4 rows over lists | The same over a row's own list, or over the joined ones of `pair_lists` and `four_lists` | Two rows a list win at 32,000 tokens, and are on by default |
| `split_lists` | Four rows with one list, whose two halves have products of their own and leave out the pages that only the other half chose | Loses in time, and at 32,000 tokens in fidelity. Out of the code since the review |
| The same whose lanes load all codes (`LOADS`) | The whole history when its values do not lie in pages | 0.6 ms more for the one chunk of a prompt that sees the whole history. Off |
| Keys held for 16 or 32 rows with the present kernels | The issue's first form | Not written: a tile of 32 heads already shares each load, and sums for more sets do not fit in the registers of a lane beside the running ones (arithmetic: 512 bytes) |
| Scores in FP16 with the present kernels | The issue's third form | Not written: only of use if tiles miss the limits of the tests |

## Evidence

- Code: [attention_tile.metal](../../modules/apple-m5-pro/qwen4/compute/src/prompt/attention_tile.metal), `Attention::with_tiles` in [attention.rs](../../modules/apple-m5-pro/qwen4/compute/src/prompt/attention.rs), and the switch `attention_tiles`
- In the emulation of the device, rows of a chunk differ from plain steps by an rms of 2.7e-3 over the whole history and 2.6e-3 over lists. The present kernels have 2.8e-3 and 1.7e-3, and the limit is 1e-2. Rows that take a new reference in most turns give the same figures
- There, the test of rows that choose their blocks passes with tiles over their own lists and over lists of four rows. Both leave 1 of 15 rows over the limit, as the present kernels do

- On the Mac mini at `311643fb`, first token in ms, mean of two mirrored visits ([every visit](../../benchmarks/results/qwen4-prompt/attention-tiles.tsv)). That commit stored the values in runs of four tokens, in every arm. The code now reads the order of main, runs of 32, with its times below:

  | Arm | 4,000 tokens | 32,000 tokens |
  | --- | ---: | ---: |
  | `best`, the three kernels | 1,887 | 15,583 |
  | with `attention_tiles` | 1,810 | 14,663 |
  | and `pair_lists` | | **14,393** |
  | and `four_lists` | **1,781** | |

- The stages of the attention without its products, ms, one visit ([every stage](../../benchmarks/results/qwen4-prompt/attention-tiles-stages.tsv)):

  | Tokens | The three kernels | Tiles over the history | Tiles over lists of 1 | of 2 | of 4 |
  | ---: | ---: | ---: | ---: | ---: | ---: |
  | 4,000 | 165 | 16 | 66 | 41 | 37 |
  | 32,000 | 1,984 | 16 | 1,038 | **771** | 828 |

- The products of lists of 1, 2 and 4 rows need 400, 540 and 715 ms at the peak, and their loads fall with 2,048, 1,382 and 910 blocks for four rows (arithmetic from the measured lengths). So loads bound the first, and products the last. That is the case for `split_lists`: the loads of four rows with the products of two
- With made keys, one chunk of 2,048 rows and ten blocks at 32,000 tokens takes 188.0 ms with the three kernels, 121.0 with tiles and 116.3 with lists of two rows. The older kernel over joined lists takes 455 to 720, so it left the code. Groups in the order of the two key heads are 9 ms faster than in turns
- The device test and the two prompt tests that cover the form pass on the M5 Pro
- In the order of main, at `6186c3a5`, on top of the dense products of [pull request 180](https://github.com/ddonofrio/lwie/pull/180), first token in ms, mean of two mirrored visits ([every visit](../../benchmarks/results/qwen4-prompt/attention-tiles-main.tsv)):

  | Arm | 4,000 tokens | 32,000 tokens |
  | --- | ---: | ---: |
  | `best-attention_tiles-pair_lists`, the forms of main | 1,692 | 14,373 |
  | `best`, tiles with `pair_lists` | **1,585** | **13,111** |
  | `best+split_lists` | 1,586 | 13,255 |

  The peak of the memory is the same in the three, 18.84 GB
- `split_lists` loses to `pair_lists` against its prediction of 0.14 s less: its stage over lists takes 990 ms at 32,000 tokens against 937, and the rest of the prompt is the same. Its cause is not measured
- The fidelity gate by the prompt route passes at `6186c3a5` with the default forms: 95.43% of first choices against a mark of 94.51%, and 96.07% of the odds against 95.07%. Its texts are shorter than 2,051 tokens, so it never runs the lists
- At 4,000 tokens `pair_lists` changes the first token, and **it is no near tie**: token 791 leads 248044 by 1.36, where the forms of main give 248044 by 5.01 and `split_lists` by 5.44. At 32,000 tokens all give the same one
- The kernels are not the cause as far as the tests see. With 3,935 tokens before a chunk, where rows leave out half of the blocks, every form of tiles differs from plain steps by an rms of 2.6e-3 (emulation), and the kernels of main by 2.3e-3. The last row of the prompt with `pair_lists` is as far from that of main's forms (0.355) as plain steps are (0.375). That fits a position where any rounding moves the experts
- At that position **Splash, plain steps and main's forms all give 248044**, by 5.3 to 6.7, 5.7 and 4.2 to 5.0. So `pair_lists` is the odd one out there. Over the 513 positions around it (prefixes of 3,489 to 4,001 tokens of `long.txt`, `d795a841`) it is no farther from Splash or from plain steps than main is ([every pair](../../benchmarks/results/qwen4-prompt/attention-position.tsv), [program](../../benchmarks/results/qwen4-prompt/position.py)):

  | Rows of 513 positions | main's forms | `attention_tiles` with `pair_lists` | with lists of one row | with `split_lists` | plain steps |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | Same first choice as Splash | 86.5% | 87.1% | 85.0% | 85.4% | 85.8% |
  | Mean KL from Splash | 0.486 | 0.386 | 0.452 | 0.420 | 0.488 |
  | First choices that differ from Splash's by over 1 on both sides | 33 | 25 | 33 | 30 | 30 |
  | Same first choice as plain steps | 85.6% | 86.4% | 86.4% | 85.8% | |
  | First choices that differ from those of plain steps by over 1 | 33 | 30 | 37 | 32 | |

- The text is a sensitive one: Splash and our plain steps differ clearly at 30 of the 513 positions. The position is too: with `split_lists`, seven more tokens after it only change the last joined list, and move the lead of 248044 from 0.56 to 5.56
- **The rows leave main's at block 3, the first attention, by rounding.** `plain_step trace` at `81a57242` gives the distance of each row from that of main's forms after every block. The control keeps main's attention and changes only the kernel of the experts (`@pair-4`), so it differs from block 0 on:

  | After block | `pair_lists`, mean of 512 rows | the row of the changed token | lists of one row, mean | that row | the control, mean | that row |
  | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
  | 2 | 0 | 0 | 0 | 0 | 5.4e-3 | 3.6e-3 |
  | 3 | 2.3e-3 | 0 | 2.3e-3 | 0 | 7.7e-3 | 3.9e-3 |
  | 10 | 3.0e-2 | 1.3e-2 | 3.1e-2 | 1.5e-2 | 4.2e-2 | 2.0e-2 |
  | 11 | 4.7e-2 | 8.3e-2 | 4.9e-2 | 8.3e-2 | 6.0e-2 | 7.3e-2 |
  | 19 | 0.16 | 0.16 | 0.16 | 0.21 | 0.18 | 0.19 |
  | 38 | 0.24 | 0.76 | 0.24 | 0.83 | 0.26 | 0.28 |

  The first difference is that of the kernel tests, 2.3e-3. The model makes it a hundred times larger on the way, and does the same with the control. The row itself makes its one jump at block 11, another attention block, in all three. With lists of one row it ends farther from main's than with `pair_lists`, and still gives main's token. Which near-equal choice makes the jump at block 11 is not measured
- Texts of 8,000 and 32,000 tokens, measured in [pull request 150](https://github.com/ddonofrio/lwie/pull/150) with these forms on: replies pass the mark at both. The prompt's own rows pass at 8,000 and miss it at 32,000, 93.75% against 94.03%, where a run without these forms passes. The difference is inside the noise of four texts
- A longer run with four times the texts, by a rule fixed before it, shows no harm at 32,000 tokens: replies 95.70% of first choices with these forms and 95.39% without, against a mark of 94.59%, and the prompt's own rows 95.40% and 95.35%

## Conclusion

- `attention_tiles` with `pair_lists` is the default: 8.8% less time to the first token at 32,000 tokens and 6.3% at 4,000, over main with its other faster forms. The targets of the issue, 80 ms and 1 s for the attention, are met with 60 and 825 ms.
- The fidelity gate passes, and so does the longer run at 32,000 tokens. So both forms stay on at every length.
- The first token that changes at 4,000 tokens comes from rounding that the model amplifies, and not from an entry that a row lost.

## History

- 2026-12-25 · Opened before the first run, with the kernels proved in the emulation.
- 2026-12-25 · First times on the Mac mini. Tiles over lists of two rows become the default.
- 2026-12-25 · The order of values in fours is not decided, so the kernel goes to main without it. One function of the kernel knows the order.
- 2026-12-25 · Second turn on the Mac mini, on main: the gate passes, the gain holds, and `split_lists` loses.
- 2026-12-25 · The longer run on long texts shows no harm, the trace finds rounding at the first attention block, and the device tests pass at `81a57242`, with the first token 6.6% sooner at 4,000 tokens and 8.6% at 32,000. Closed.
- 2026-12-25 · Another cut of the same prompt paired other rows and changed bits, found by the work on resumed prompts ([issue #94](https://github.com/ddonofrio/lwie/issues/94)). Pairs now begin at even positions, and a test compares cuts past 2,051 tokens bit for bit.
- 2026-12-29 · `four_lists` left the code: 828 ms against 771 for its stage at 32,000 tokens. [An independent review](https://github.com/ddonofrio/lwie/issues/191#issuecomment-8190712490) asks for its whole prompt against `pair_lists` at 2,500, 4,000 and 8,000 tokens first, because its stage was 37 ms against 41 at 4,000. [The last commit that has it](https://github.com/ddonofrio/lwie/blob/95430c05/modules/apple-m5-pro/qwen4/compute/src/prompt/forms.rs).
