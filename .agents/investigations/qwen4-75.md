# QWEN4-75 · What does the long history cost a Qwen4 prompt, and how much of it can go?

**Status.** Open · **Stage.** Prototype · **Scope.** Prompt pass of Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, rows that see more than 2,051 tokens · **Opened.** 2026-12-25

## Reason

[Issue #171](https://github.com/ddonofrio/lwie/issues/171). [The times by stage](../../benchmarks/results/qwen4-prompt/README.md) give 18.2 of the 80.3 s to the first token at 99,000 tokens to five stages: the scores of the blocks of tokens 8.7 s, their choice 0.6, and the values, scores and weights of the attention 6.1, 2.0 and 0.8.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The scores of the blocks grow with the square of the prompt. The attention over 512 blocks costs each row the same, but each row gathers 2 MB of codes for each attention block, 43 GB for a chunk of 2,048 rows and ten blocks (arithmetic) |
| Mechanism, scores | The exact scores run on the ALUs in FP32, 16 sums for each head. The matrix units take BF16 queries, and a bound on the rounding leaves few blocks open, whose exact scores follow |
| Mechanism, attention | Neighboring rows choose nearly the same blocks. A joined list reads each of them once for two or four rows. The matrix units also take 32 rows of queries and not eight, and the scores and weights stay in the memory of a threadgroup |
| Prediction | `near_blocks` removes more than half of the scores and the choice. A joined list of four rows gains if it has fewer than about 1,500 blocks |
| Control | The present kernels in the same process |
| Inputs | `long.txt` of [QWEN4-43](qwen4-43.md), 32,000 and 99,000 tokens |
| Invariants | Every row has exactly the blocks of the exact scores, and sees no other. The sums of the attention are added in another order, so they agree within the limit of the prompt pass and not bit for bit |
| Falsifier | The whole prompt gains less than the spread between `best` and `again` |
| Decision | A form joins `Forms::BEST` where the whole prompt gains |

**How Splash does it** (`4250b866`). It pools the index keys and writes a mask of each row's blocks (`runtime/model/Qwen4ExpTarget.cpp:429-500`). Four rows share a list, each entry a block with a bit for each row (`runtime/metal/abi/PagedAttention.h:71-100`). A threadgroup scores 128 tokens at a time, weighs them against the largest score so far, and adds the values (`runtime/metal/kernels/common/sparse_chunk_tile.h`). LWIE takes the shared list and the running reference from it. LWIE's own parts are the near scores with a bound, and the choice in the same kernel.

**Another cost of the values.** Values lie by dimension in pages of 32 tokens. A chosen block has four of those 32, so its values are an eighth of each cache line that they touch (arithmetic). Joined lists share those lines among rows. Values stored in fours would avoid the waste, but the dense attention of shorter histories reads whole pages. Issue #92 times that order.

## Evidence

- Code: [choice_units.metal](../../modules/apple-m5-pro/qwen4/compute/src/attention/choice_units.metal), [shared.metal](../../modules/apple-m5-pro/qwen4/compute/src/prompt/shared.metal), [attention.rs](../../modules/apple-m5-pro/qwen4/compute/src/prompt/attention.rs), and the switches `near_blocks`, `pair_lists` and `four_lists`
- In the emulation of the device, the near form lists the blocks of the scalar scores for histories of 2,064 to 33,001 tokens, with groups of equal scores across the last place. 220 of 8,192 blocks a row need an exact score with made keys
- There, rows over joined lists of one, two and four rows have the lists of the exact choice, and differ from plain steps by an rms of 1.7e-3, as the present kernels do
- On the small model past 2,051 tokens, the new forms leave as many rows over the limit as the present ones, 1 of 15
- **Missing.** Every time, and every check on the Mac mini. How many blocks four rows of a real prompt share.

## History

- 2026-12-25 · Opened before the first run, with the kernels proved in the emulation.

## Next step

Time the forms in the whole prompt, and each step of a chunk alone with `prompt_attention_time` at 4,098 to 129,000 tokens.
