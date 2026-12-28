# SPEC-05 · Do passes of up to thirty-two rows, stored FP16 rows and overlapped lanes put two to eight requests clearly ahead?

**Status.** Confirmed · **Stage.** Device test · **Scope.** Two, four and eight simultaneous requests, OmniCoder-9B Q8_0 on Apple M5 Pro · **Opened.** 2026-12-28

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

Apple M5 Pro on the steady testbed, revision `7224ce1a`, 2026-12-28. Every process was accepted at its first attempt.

- **Beside llama.cpp** `7b923e60`, requests of 10,000 tokens of code and 1,024 more each, in one session in mirrored order. Every token equals the reference:

| Requests | MTP | LWIE, tokens/s | llama.cpp, tokens/s | LWIE with 16 columns |
| ---: | --- | ---: | ---: | ---: |
| 2 | on | 227.29, 226.27 | 112.65 | the same passes |
| 4 | on | 353.39, 352.91 | 122.62 | 235.63 |
| 8 | on | 338.49 | not run | 258.14 |
| 8 | off | 166.20, 166.42 | 154.87, 155.04 | the same passes |

  llama.cpp ran once at two and at four requests. At eight with MTP it gave 199.09 in [SPEC-04](spec-04.md).
- **Whole steps** at 10,000 tokens, medians. Eight requests of one row: 61.64 ms with the exact products, 50.52 with positions rounded in registers, 49.59 with positions stored once, 48.32 with the concurrent encoder too. Two requests of eight rows take 40.33 ms, four of four 42.40, four of eight 58.03 and eight of four 62.71.
- **Choosing tokens as a verdict does**, from half of the vocabulary's bits first, takes 49.67 ms in place of 48.32. It is out.
- **Bits.** A concurrent pass gives the scores of a serial one, bit for bit, in six shapes with both kinds of products. The rollback, the group of eight tails and the paired drafts pass.
- **First choices** after 512 tokens, 2,048 positions: 99.85% are those of plain steps in passes of 8 and of 32 columns, and 99.90% in 16.
- **Code and prose**, prompts of 400 tokens, 160 more each, tokens/s with 8 (exact), 16 and 32 columns, means of two runs:

| Text | Requests | 8 | 16 | 32 |
| --- | ---: | ---: | ---: | ---: |
| Code | 2 | 108.0 | 183.9 | 183.8 |
| Code | 4 | 126.5 | 259.7 | 316.2 |
| Code | 8 | 156.1 | 283.7 | 328.8 |
| Prose | 2 | 67.5 | 64.6 | 64.8 |
| Prose | 4 | 105.8 | 118.8 | 119.0 |
| Prose | 8 | 156.2 | 211.3 | 207.3 |

- **Two requests of prose lost 4%**, and one of their two replies left the one of the request alone. Two changes answer it, at `ffe04a35`. Two live requests keep the exact passes until the drafts of one are accepted seven times in ten. The plan takes the costs of the whole steps above, where thirty-two columns cost more than predicted and sixteen less, and an estimate of the head's acceptance that chance hits move less.
- **On Linux.** The kernels, run on a CPU, stay within 6e-4 of the products in FP64 in every layout. A unit test of the macOS module, which also runs on Linux in a build without its Metal calls, encodes joint passes of two to eight sequences and finds a barrier between every two dispatches that share a buffer position one of them writes.
- **Limits.** The long runs are code, where nearly every draft is right. The service answers one request at a time, so these figures are those of the native session.

## History

- 2026-12-28 · **Confirmed.** Two and four requests with MTP generate at 2.0 and 2.9 times the rate of llama.cpp, and eight without it 7% faster.
- 2026-12-28 · Opened with the three changes, untimed.

## Next step

Measure the repair for two requests of prose, and repeat the runs with MTP under the new plan.
