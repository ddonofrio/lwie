# QWEN4-17 · Select the top 20 exactly without scoring the whole Q6_K head

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B, `output.weight` in Q6_K, top_k 20 · **Opened.** 2026-12-24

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
| Inputs | The hidden rows that the reference records on the real file. Not available yet |
| Invariants | The same 20 tokens in the same order, with the same f32 scores |
| Falsifier | No scheme reads less than the whole head on average, for passes of 1, 4, 8 or 16 rows |
| Measurement | Bytes read by both passes, for three sources of seeds. Counting needs no clock |
| Decision | A scheme that reads less goes on to a kernel and a timing on the device. If it wins only for some pass sizes, it is used for those |

## Evidence

- [How Splash selects, the rule for ties and the schemes](../../modules/apple-m5-pro/qwen4/head.md)
- Code: [the bounds](../../modules/apple-m5-pro/qwen4/compute/src/head.rs) and [the program that counts](../../modules/apple-m5-pro/qwen4/compute/examples/head_bounds.rs)
- Tests: [the comparison with full scoring](../../modules/apple-m5-pro/qwen4/compute/tests/head.rs), on synthetic blocks
- **Missing.** Every count on the real head, and every timing.

## History

- 2026-12-24 · Opened with the reading of Splash, the bounds and their tests. No result yet.

## Next step

Run the program on the Mac mini with the real head and the rows that [QWEN4-14](qwen4-14.md) records.
