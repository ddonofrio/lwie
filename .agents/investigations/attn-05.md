# ATTN-05 · Can the matrix reader give the tokens of the chunked reader?

**Status.** Open · **Stage.** Study and simulation, no device run · **Scope.** Qwen3.5 (OmniCoder 9B Q8_0) on Apple M5 Pro, sessions with a head · **Opened.** 2026-12-29

## Reason

[Issue #63](https://github.com/ddonofrio/lwie/issues/63). The FP16 matrix reader shortens drafted replies by 4% to 26%, but [one of three code requests](https://github.com/ddonofrio/lwie/issues/63#issuecomment-8197729205) leaves the reply of the chunked reader at output token 459. Its code and record, ATTN-04, are in commit [`f37d4aa3`](https://github.com/ddonofrio/lwie/tree/f37d4aa3). [ATTN-03](attn-03.md) had tried one exact reader and lost.

## Explanation

**Equal bits: not with the matrix units.** The chunked reader fixes the order of each FP32 sum: chains of eight products, then a sum over 32 lanes, and one chain in key order for each value channel. `matmul2d` chooses its own order, which the kernel cannot set. Exact inputs would still leave other last bits.

**Nearly equal: two FP16 numbers for each query element and each weight.** A product of two FP16 numbers is exact in FP32, so the pair moves the error from FP16 to FP32 rounding. [attention_words.py](../../benchmarks/attention_words.py) compares the forms with the chunked order on random keys and values. Relative error of one read, median of 40, at 9,313 and 60,000 keys:

| Query numbers | Weight numbers | 9,313 | 60,000 |
| ---: | ---: | ---: | ---: |
| 1 | 1 (the reader of `f37d4aa3`) | 4.3e-4 | 4.3e-4 |
| 2 | 1 | 1.5e-4 | 1.8e-4 |
| 1 | 2 (`ATTENTION_MATRIX_SPLIT` as it is) | 4.1e-4 | 3.9e-4 |
| 2 | 2 | 1.2e-6 | 2.8e-6 |
| The chunked reader against FP64 | | 4.2e-7 | 7.8e-7 |

- Both pairs are needed. The switch in the code splits only the weights and removes almost nothing.
- With both, the error is 150 to 360 times smaller and within four times the chunked reader's own. If replies part in proportion to it, they part that much less often. This is an estimate, and no guarantee of equal tokens.
- The price is a second product for the scores and one for the values. From the times of ATTN-04, a pass of 5 rows takes 35.0 ms at 3,000 positions and 49.7 at 100,000. If all the attention time doubled, the pass would take about 65 ms at 100,000, against 68.7 with the chunked reader, so the gain there should lie between 5% and 28%. At 10,000 the same sum gives 37.5 ms against 37.7.

**Equal bits: a faster reader in the SIMD groups.** This stays possible and was not ruled out. The chunked reader spends 6.5 ms on a further row at 100,000 positions, about 1 T multiply-adds a second where ATTN-03 assumed 2.6. Three parts of the kernel do other work than multiply, and each can change without moving a bit:

1. **Weights.** In the value loop a lane loads four weights from threadgroup memory, one for each head, for eight multiply-adds. They lie `CHUNK` apart. Stored as `scores[local][head]`, one `float4` load brings them all.
2. **Short groups.** A chunk is 64 keys. Each group loads its queries, passes two barriers and writes four records of 260 floats for them. One group can walk several chunks of a row and keep its queries, with the same chunks and records.
3. **Registers.** By count, a lane of ATTN-03's joint reader holds 256 bytes of keys, 128 of queries and its products while it scores, so spills are plausible and not shown. `maxTotalThreadsPerThreadgroup` of its pipelines gives a first sign. The chunked reader holds 16 key values at a time and has no such load.

Changes 1 and 2 also serve plain steps and sessions without a head. Their gain is unknown. If a further row fell to 2.6 T, a pass of 5 rows at 100,000 positions would save about 16 ms of 68.7. That is a ceiling.

**A second look at near ties gives no guarantee either.** A pass could run again with the chunked reader when the first two choices lie close. The K/V entries and states that earlier passes wrote keep their rounding, so equal tokens would rest on a measured margin.

| Field | Record |
| --- | --- |
| Prediction | Change 1 keeps every bit and shortens a pass of 5 rows at 100,000 positions. The reader with two pairs gives the plain reply in all of SPLASH-04's requests |
| Falsifier | Change 1: a different bit, or no less time at 10,000 and 100,000. Two pairs: a request that parts, or 5 rows at 10,000 no faster than the chunked reader |
| Decision | An exact reader needs no approval and goes in where it gains. The reader with two pairs changes last bits, so it returns to the maintainer with the count of replies that part |

## Evidence

- Code: [attention_chunked.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_chunked.metal) (`attention_chunk_split`), [attention_matrix.metal](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_matrix.metal), and the joint reader at [`95430c05`](https://github.com/ddonofrio/lwie/blob/95430c05/modules/apple-m5-pro/qwen3.5/compute/src/attention_rows.metal)
- Simulation: `python3 benchmarks/attention_words.py 9313` with NumPy 2.5.3. It uses random data and NumPy's order of sums in place of the matrix units
- **Missing.** Every device figure. Change 1 is written and the other forms are not. In an emulation of its kernel on the processor, seven cases of 1 to 141 positions and 1 to 5 rows gave the outputs and partials of the present one bit for bit

## History

- 2026-12-29 · Opened with the study of both kernels and the simulation.
- 2026-12-29 · Change 1 written as `ChunkedReader::Packed` in commit [`2564df8a`](https://github.com/ddonofrio/lwie/commit/2564df8a). The next commit takes it out until the Mac has checked its bits and timed it.

## Next step

On the Mac, at `2564df8a`: `attention_chunked_metal.swift`, then `packed_weights_bits_and_pass_times` at 1,000, 10,000, 50,000 and 100,000 positions. If it gains, it goes in for plain steps and sessions without a head too. Then change 2 the same way. The reader with two pairs follows from `f37d4aa3` if the exact one leaves time behind.
