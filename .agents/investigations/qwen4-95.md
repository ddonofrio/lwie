# QWEN4-95 · Can a long prompt choose its blocks from fewer near scores?

**Status.** Confirmed · **Stage.** Used by default · **Scope.** Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, rows that see more than 2,051 tokens · **Opened.** 2026-12-25

## Reason

[Issue #171](https://github.com/ddonofrio/lwie/issues/171). At 99,000 tokens the near scores of the blocks take 0.86 s of a prompt and the choice from them 1.22 ([QWEN4-75](qwen4-75.md)). Splash chooses from scores of rounded rows, with no exact ones. LWIE's own form of that, `rounded_blocks`, took half the time and changed the first token there, so it stayed off.

## Explanation

| Field | Record |
| --- | --- |
| Observation | `lwie_choice_settle` reads every near score of a row, and computes the exact score of 220 of 8,192 blocks with made keys |
| Mechanism | FP16 queries round an eighth as much as BF16 ones, so fewer blocks stay open. The highest near score of eight neighbors says whether any of them can be among the best 512, so the scores of most eights are never read |
| Prediction | The choice takes less than half, and a prompt of 99,000 tokens 0.6 to 0.8 s less |
| Control | `best-sifted_blocks`, which runs `near_blocks`, in the same process |
| Invariant | The blocks of the exact scores, so the same bits |
| Falsifier | A margin of the first token that differs from the control's |

## The form

`Forms::SIFTED_BLOCKS`, in [choice_sift.metal](../../modules/apple-m5-pro/qwen4/compute/src/attention/choice_sift.metal). With M the widest bound of a row, the 512th exact score lies within M of the 512th near one. A block is in above that by 2 M, out below it by 2 M, and gets its exact score in between.

The matrix units stay within 4.2e-8 of the lengths of query and key in the emulator, and `near_scores_keep_their_bound` holds them to 1/16 of the 2^-16 that the bound allows, on the Mac too.

## The first version chose other blocks now and then

At 32,000 tokens it gave a margin of 4.026 to 4.450, another one in each of eight visits, where the control gave 3.885 every time. Every device test passed.

- **Cause.** Each SIMD group read the highest score that every other one had left in threadgroup memory, and then wrote its count into the same place. Rows with 513 to 4,095 complete blocks had no barrier between the two. A slow group then took a count for a score.
- **Repair.** One `threadgroup_barrier`. The margins since then equal the control's in every visit: 14 of each arm at 4,000, 8,000 and 32,000 tokens, and one at 99,000.
- **A test on the device does not guard it.** `every_way_chooses_the_same_blocks_each_time` passed 3 of 3 runs there without the barrier. In the emulator of the Mac code, `EMU_APART=1` runs each SIMD group alone up to the next barrier of its threadgroup. The same test then fails in its first round without the barrier, and passes with it.
- **What guards it.** Since 29 December, `tests/choice_apart.rs` does the same in the repository, on Linux and on every pull request. Without the barrier, the sifted choice gives other blocks at 2,600 and 9,001 tokens in each run.

## Results

Mac mini, 28 December 2026, the fan at its maximum. First token in ms, sifted against near in the same visit:

| Tokens | Accepted process, 2 visits: near, sifted | All 7 processes, 14 visits: near, sifted | Same visit, median | Faster in |
| ---: | ---: | ---: | ---: | ---: |
| 4,000 | 1,319.8, 1,315.6 | 1,313.9, 1,313.4 | -1.0 | 10 of 14 |
| 8,000 | 2,640.0, 2,627.4 | 2,629.9, 2,621.6 | -8.8 | 14 of 14 |
| 32,000 | 10,843.5, 10,749.5 | 10,842.7, 10,751.7 | **-92.8** | 14 of 14 |
| 99,000 | 35,749.9, 34,810.3 (one visit) | | **-939.6** | 1 of 1 |

**`steady.py` accepted only the first of the four processes up to 32,000 tokens.** It refused the other three, and the repeat of each, because the GPU reached 99 °C or more. The arms take turns within a process, and the accepted one shows the same gain. The process at 99,000 tokens was accepted.

At 4,000 tokens the device works 1.5 ms less in 14 of 14 visits, and the first token hardly shows it.

Stages at 99,000 tokens, ms, with the first version and products of four rows, in a process refused for heat:

| Stage | Near | Sifted |
| --- | ---: | ---: |
| Scores of the blocks | 858.5 | 735.3 |
| Choice of the blocks | 1,220.3 | 436.9 |

Sizes, a chunk of 2,048 rows in ten attention blocks with made inputs, accepted, GPU ms:

| Form | Scores, 32,000 | Choice, 32,000 | Scores, 100,000 | Choice, 100,000 |
| --- | ---: | ---: | ---: | ---: |
| Near | 10.67 | 30.49 | 37.69 | 99.65 |
| Sifted, products of 4 rows | 8.94 | 17.50 | 33.03 | 44.49 |
| The same, peaks of 4 blocks | 8.87 | 15.90 | 33.08 | 43.37 |
| **Products of 8 rows, the default** | **7.72** | 16.49 | **29.30** | 40.76 |
| Products of 8 rows, 32 rows a group | 7.90 | 16.75 | 29.94 | 41.20 |
| Products of 4 rows, 32 rows a group | 9.20 | 17.64 | 35.45 | 46.44 |

The part for scores and choice in this table times both together under "Choice".

## Conclusion

The sifted choice is the default for prompts. Products of eight rows are the fastest at both lengths. Peaks of four blocks take less than those of eight beside products of four rows. They were not timed with products of eight, and made inputs scatter the best blocks more than a text does.

## Not done

- Passes of a reply keep `Scoring::Near`. The sifted form was not timed there.
- Peaks of four blocks with products of eight rows on a real text.

## Record

- 2026-12-25 · Written, and proved in the emulator. Not timed.
- 2026-12-28 · First times, changing margins, the cause and its repair. On by default.
- 2026-12-29 · A test of the CI finds the lost barrier ([issue 257](https://github.com/ddonofrio/lwie/issues/257)).
