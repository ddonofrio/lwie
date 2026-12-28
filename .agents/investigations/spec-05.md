# SPEC-05 · Do passes of up to thirty-two rows, stored FP16 rows and overlapped lanes put two to eight requests clearly ahead?

**Status.** Open · **Stage.** Implemented, untimed · **Scope.** Two, four and eight simultaneous requests, OmniCoder-9B Q8_0 on Apple M5 Pro · **Opened.** 2026-12-28

## Reason

Two points are level with llama.cpp: generation of four requests with MTP (125.2 against 122.5 tokens/s) and of eight without it (159.1 against 154.5). Two requests with MTP lead by 8%. Issues [#232](https://github.com/ddonofrio/lwie/issues/232), [#233](https://github.com/ddonofrio/lwie/issues/233) and [#229](https://github.com/ddonofrio/lwie/issues/229) ask for these three changes.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Sessions of fewer than eight sequences verify drafts in passes of eight rows with exact products. In a session of eight, the plan gives one request seven drafts, which costs seven rounds of the head, while the others get one |
| Mechanism | In the matrix units a row costs little beside the read of the weights, so two requests fill sixteen columns with drafts and four fill thirty-two. The plan counts rounds of the head, so equal requests draft equally deep. Without MTP, the products of a pass read positions rounded once in memory, and a concurrent encoder overlaps the convolution, delta step and attention of the lanes |
| Prediction, calculated | With MTP on code: about 250 tokens/s for two requests, 265 for four in sixteen columns and 380 in thirty-two, 395 for eight. Without MTP, eight requests take 2.5 to 5 ms less than 49.7 |
| Control | The same build with 8 or 16 columns (`LWIE_SPEC_COLUMNS`) and with `LWIE_SPEC_MATRIX=0`. Whole steps with each change alone. llama.cpp in mirrored order |
| Invariants | Passes of one sequence and plain steps keep their bits. A concurrent pass keeps the bits of a serial one. At least 98% of the first choices are those of plain steps |
| Falsifier | A width that does not raise the rate of its number of requests on code, or lowers it on prose. A reply that leaves the reference. Eight requests without MTP within 3% of llama.cpp |

## Evidence

- **On Linux.** The kernels, run on a CPU, stay within 6e-4 of the products in FP64 in every layout. A host test encodes joint passes of two to eight sequences and finds a barrier between every two dispatches that share a buffer position one of them writes.
- **On the Mac.** Nothing yet.

## History

- 2026-12-28 · Opened with the three changes, untimed.

## Next step

One turn of the Mac: bits, whole steps, first choices, code and prose with two, four and eight requests, then the same requests beside llama.cpp.
