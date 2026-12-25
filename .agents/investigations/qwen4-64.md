# QWEN4-64 · Can the choice of 512 blocks cost little more than reading its keys?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B on Apple M5 Pro, ten attention blocks, 1 to 16 rows, 2,052 to 131,072 tokens · **Opened.** 2026-12-25

## Reason

[Issue #148](https://github.com/ddonofrio/lwie/issues/148). The first times of [QWEN4-44](qwen4-44.md) show that the choice is the largest part of the attention in a long context.

## Explanation

| Field | Record |
| --- | --- |
| Observation | At 32,000 tokens the scores of the ten blocks take 0.456 ms at 1 row, 1.586 at 4, 3.076 at 8 and 6.068 at 16, and the selection 0.127 to 0.249. At 4,000 tokens the scores take 0.086 to 0.343 and the selection 0.047 to 0.080 |
| Mechanism | A further row adds 0.37 ms for 82 million additions and products, about 0.2 of 10^12 a second, which is far below what the GPU can do. Reading 20 MB of keys takes 0.07 ms by bandwidth. In the first kernel every lane reads all the queries from the memory of its group, 2 KB for each row and block, and holds a whole key of 512 bytes. A lane that computes one of the 16 partial sums needs an eighth of each query, which fits in registers. Competing explanation: the rounded products and the order of the sums limit the arithmetic itself, and then another layout changes little |
| Prediction | The scores at 32,000 tokens and 8 rows take less than 1 ms, and less than 0.2 ms at 1 row. The selection takes about a third less at 32,000 tokens, with two turns in place of three |
| Limit of the gain | 3.0 ms a pass at 8 rows and 0.39 at 1 row, at 32,000 tokens |
| Control | The kernels before the change, built from the commit before and timed in the same turn with the same program |
| Inputs | Synthetic keys and queries, 4,000, 32,000 and 128,000 tokens |
| Invariants | The chosen blocks equal those of the reference with BF16 index keys exactly, so no output changes |
| Falsifier | The scores at 32,000 tokens and 8 rows take 1.5 ms or more |
| Measurement | `attention_time choice 6 4000 32000 128000` from [the timing](../../modules/apple-m5-pro/qwen4/compute/examples/attention_time.rs), in both builds, one after the other and back |
| Decision | Each form is the default at the rows and lengths where it wins by more than five times the noise in all rounds |

**If the scores still cost much more than their reads.** The matrix units can score with queries in BF16. The keys are BF16 already, so only the queries round. The exact kernel then scores again the blocks that the rounding leaves open. Metal gives no bound for the error of the matrix units, so the margin would need its own proof or a check that finds a wrong choice. That is why the exact form comes first.

## Evidence

- Code: [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/attention/choice.metal) and [their Rust side](../../modules/apple-m5-pro/qwen4/compute/src/attention/choice.rs)
- Tests: [the choice against a scalar one](../../modules/apple-m5-pro/qwen4/compute/tests/choice.rs)
- [The note](../../modules/apple-m5-pro/qwen4/attention.md#past-2051-tokens) with the design
- Times on the Mac mini, below. Four runs, new, old, old, new. The range over all rounds of both runs of a build is under 5% of its median, and most are under 1%.

GPU ms of the scores of ten blocks, before and after, with the run lengths that are the default now:

| Rows | 4,000 tokens | 32,000 tokens | 128,000 tokens |
| --- | --- | --- | --- |
| 1 | 0.086 → 0.048 | 0.455 → 0.110 | 1.496 → 0.326 |
| 2 | 0.123 → 0.063 | 0.830 → 0.165 | 2.873 → 0.697 |
| 3 | 0.160 → 0.063 | 1.206 → 0.208 | 4.325 → 0.853 |
| 4 | 0.196 → 0.090 | 1.580 → 0.289 | 5.798 → 1.387 |
| 6 | 0.269 → 0.119 | 2.334 → 0.436 | 8.774 → 1.869 |
| 8 | 0.343 → 0.138 | 3.088 → 0.587 | 11.65 → 2.387 |
| 12 | 0.336 → 0.184 | 4.548 → 1.025 | 16.24 → 3.342 |
| 16 | 0.342 → 0.211 | 6.040 → 1.199 | 21.66 → 4.279 |

The first run of the new build gave the figures after the arrow. The last run agrees within 1%.

- One row at 128,000 tokens reads 82 MB of keys, 0.27 ms at 307 GB/s, so its 0.33 ms are nearly all reads. From two rows on the arithmetic leads: 0.075 ms a row at 32,000 tokens and 0.27 at 128,000, at 16 rows.
- With two rows in a lane, a dispatch of more than about 32 groups took 1.4 to 1.9 times as long for the same work at 4,000 and 32,000 tokens. The cause is not measured. The memory of the groups is the first suspect: 24 KB each, and the registers. The length of a run now follows the history so that there are at most 32 groups where 512 blocks allow it.
- The shorter selection won nothing with equal scores everywhere, the only case timed (see the history). It took 0.001 to 0.036 ms more than the old one at every length, and it is out.

## History

- 2026-12-25 · Opened, with the figures of the turn on the Mac mini of 2026-12-24. The new kernels ran in the emulation of the lanes on the CPU. Rows of a tree and of a prompt choose the blocks of the scalar form at 2,064 to 131,060 tokens, with equal scores across the last place, and also when a few scores are far larger than the rest. Nothing was timed.
- 2026-12-25 · Timed on the Mac mini against the kernels before the change. The scores at 32,000 tokens and 8 rows take 0.59 ms, under the 1 ms of the prediction, and 0.11 at 1 row, under 0.2. All device tests pass, the full context included. Two turns in place of three saved nothing in the selection, so the selection is the old one again.
- 2026-12-25 · A tree row did not have the bits of its plain steps on the CI's virtual M1, twice alike. The tests now compare every score bit by bit. There, with one row, only the last of the four pairs of blocks of a turn had wrong scores, and only some of them. So the lane that adds the sums seems to read the last ones before they are written, in spite of the barrier of the SIMD group. The cause was not proven further. On every chip but the M5 Pro the sums now go from lane to lane in registers.

- 2026-12-25 · Second turn on the Mac mini, on the M5 Pro. The test that compares the bits of every score passed 238 runs of 238, at 2,064 to 33,001 tokens with trees of 1, 3, 5 and 12 rows, and the full context passed once. The registers are far slower than the memory of the group on the M5 Pro: 0.077 against 0.049 ms at 1 row and 4,000 tokens, 2.11 against 0.93 at 8 rows and 32,000. So the M5 Pro keeps the memory of the group, on the ground of those tests. What the virtual M1 does there stays open. A `threadgroup_barrier` cannot stand in its place, because the SIMD groups of a group take different numbers of turns.
- 2026-12-25 · The same turn timed the default run lengths. One to 4 rows agree with the table within 3%. Some of the others are slower than in the first turn: 0.24 ms instead of 0.14 at 8 rows and 4,000 tokens, and 0.93 instead of 0.59 at 8 rows and 32,000. Both have 32 groups, and at 4,000 tokens 16 groups took 0.15. So a dispatch at the limit of 32 groups can fall on either side of the jump. They still beat the kernels before the change, 0.34 and 3.09.
- 2026-12-25 · The timing program was wrong in both turns: it never moved the index keys of its history to the extents, so every stored key was zero and so was every score. The scores of this change do the same work for any key, so their times stand. The times of the selection, of the attention to the chosen blocks and of the shorter selection were taken with equal scores everywhere, and the chosen blocks were the first 512. They have to be taken again. The device tests write their own keys and are not affected. The program now keeps those keys.

## Next step

Time the selection again with the corrected program. Bring in the matrix units for prompts, with an exact second look, and time them the same way: how many blocks need that look depends on the scores. Then set the run lengths again, with fewer groups from 6 rows on.
