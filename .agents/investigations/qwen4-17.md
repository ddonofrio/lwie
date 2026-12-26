# QWEN4-17 · Select the top 20 exactly without scoring the whole Q6_K head

**Status.** Confirmed · **Stage.** Device test · **Scope.** Qwen4-35B-A3B, `output.weight` in Q6_K, top_k 20 · **Opened.** 2026-12-24

## Reason

[Issue #51](https://github.com/ddonofrio/lwie/issues/51) asks whether the 20 most likely tokens can be selected exactly without scoring all 248,320 rows. Qwen3.5 does it on a Q8_0 head by bounding rows from their high bits, in [VOCAB-01](vocab-01.md). That record has no measurements, and Q6_K has another structure.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash reads the whole head, 417 MB, in every decode step, and the sampler uses 20 scores of each row. [The note](../../modules/apple-m5-pro/qwen4/head.md) cites the code |
| Mechanism | A bound from a part of each row discards the rows that cannot reach the 20th score. Competing explanation for a poor result: the bounds multiply norms, and the scores of this model are too close for them |
| Prediction | The scales alone and the stored norms keep nearly every row. The two high bits keep a part of them, and the directions reduce that part. No size is predicted, because nothing is known about the real head |
| Limit of the gain | At the 307 GB/s that Apple states for M5 Pro, reading the head takes at least 1.4 ms. A recorded cycle of Splash takes 24.4 ms, so the head is near 6% of it if bandwidth decides its time |
| Control | Full scoring by the [scalar reference](../../modules/apple-m5-pro/qwen4/compute/REFERENCE.md) |
| Inputs | The hidden rows that the reference recorded on the real file: 2,133 measured tokens of short texts and 12,511 of long ones |
| Invariants | The same 20 tokens in the same order, with the same f32 scores |
| Falsifier | No scheme reads less than the whole head on average, for passes of 1, 4, 8 or 16 rows |
| Measurement | Bytes read by both passes, for three sources of seeds. Counting needs no clock |
| Decision | A scheme that reads less goes on to a kernel and a timing on the device. If it wins only for some pass sizes, it is used for those |

## Evidence

- [How Splash selects, the rule for ties and the schemes](../../modules/apple-m5-pro/qwen4/head.md)
- Code: [the bounds](../../modules/apple-m5-pro/qwen4/compute/src/head.rs) and [the program that counts](../../modules/apple-m5-pro/qwen4/compute/examples/head_bounds.rs)
- Tests: [the comparison with full scoring](../../modules/apple-m5-pro/qwen4/compute/tests/head.rs), on synthetic blocks
- [Counts on the real head](../../modules/apple-m5-pro/qwen4/head.md#results-on-the-real-head). In the long texts the best routes read 67.2%, 71.4%, 72.9% and 74.3% of the head for passes of 1, 4, 8 and 16 rows. No scheme lost a token
- Raw output of the program: `.build/issue-51/out` in the checkout of the Mac mini, not in the repository
- Tests of the kernels: [the two parts and the selection](../../modules/apple-m5-pro/qwen4/compute/tests/head_parts.rs)
- Raw output of the timing on the Mac mini: `~/lwie-token-selection-results`
- Fidelity, footprint and the times of the head alone: [the table](../../modules/apple-m5-pro/qwen4/head.md#skipping-tokens)

## The trial on the device

[Issue #97](https://github.com/ddonofrio/lwie/issues/97) timed the bound of the four high bits with the 20 best estimates as seeds. In that first trial, with a second copy of the head, skipping was 0.31 to 0.35 ms shorter at one and two rows and 0.1 ms at 4 and 8, and 0.02 to 0.05 ms longer at 16. In every timed pass the selection had the bits that the same formula gives without skipping. By the mix of pass sizes that the loop runs, that was 0.19 ms a cycle, about 0.9%.

A second copy of the head beside the whole one takes about 190 expert slots, which costs more than that. **Decision.** The head has one copy in two parts, the engine skips tokens up to 8 rows, and the draft reads the parts too. The condition was that the smaller passes gain more than the draft and the passes of 16 rows lose.

Whole passes confirm it on the [steady testbed](../../benchmarks/steady.md): 0.36 ms less at one row, 0.28 at 4 and 0.15 at 8, all outside the range of equal runs, against at most 0.07 ms more at 9 to 16 rows. Main at 467d973e against ddfe27da, four processes of each arm in the order `ABBA BAAB`, eight accepted and none refused. [The table](../../modules/apple-m5-pro/qwen4/head.md#whole-passes-with-one-copy) has every size. **So one copy in two parts stays, and it skips up to 8 rows.**

The other times in this entry are provisional, because they came before that rule: the head alone, and the draft's run, which took 0.02 to 0.04 ms longer.

## History

- 2026-12-24 · Opened with the reading of Splash, the bounds and their tests. No result yet.
- 2026-12-24 · Counted on the real head at `d9fe5ed`. The falsifier did not occur: four high bits, alone or in a chain, read less than the whole head at every pass size. The prediction held for scales and norms. It failed for two high bits, which keep nearly every row, and 32 directions reduced the rows only from three bits on.
- 2026-12-25 · Timed on the Mac mini with a second copy of the head, then written with one.
- 2026-12-25 · Timed with one copy in whole passes and in the draft's run. It wins from 1 to 8 rows.
- 2026-12-25 · The fidelity gate passes at 1 and 8 rows, the footprint is back, and no other kernel is faster at 16 rows. Passes that select more than 240 tokens in all score the whole head.
- 2026-12-26 · Whole passes timed again on the steady testbed. The gain at 1 to 8 rows repeats.

## Next step

Time the draft's run on the steady testbed.

A tighter bound is the only way to a larger gain, because ideal seeds save less than one point more in the long texts. Not tried: a separate three-bit copy of the head whose codes are chosen to make the remainder small. Its codes alone would take 191 MB beside the head, so its gain has to be weighed against that memory.
