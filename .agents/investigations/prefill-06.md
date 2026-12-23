# PREFILL-06 · Shorten the time of short prompts

**Status.** Confirmed · **Stage.** Used by default · **Scope.** Prompts below about 1,000 positions, Qwen3.5 on Apple M5 Pro · **Opened.** 2026-12-23

## Reason

The [embeddings measurements](embed-01.md) found LWIE slower than llama.cpp on short texts: 444 ms against 52 ms at 16 IDs, 518 ms against 135 ms at 128 and 595 ms against 469 ms at 512. Short texts are the usual embeddings request, and generation takes the same prompt route. The LWIE figures come from the SDK and the llama.cpp figures from HTTP under memory pressure, so the ratios are indicative.

## Explanation

Read from code at `ee2c427`, not yet confirmed by a stage profile:

- **2 to 16 IDs run as plain steps.** `advance` starts blocks at `prefill::MIN_PROMPT` (17). Sixteen steps at about 28 ms give the measured 444 ms.
- **Every block repacks every weight matrix.** Up to 256 IDs, `Workspace::project_layout` transposes each Q8_0 matrix into scratch before the product, whatever the block's width. From 257 IDs, before this change, the FP16 route expanded each matrix instead. The cost per block hardly depends on the number of positions.
- **The last partial tile was a block of its own.** 128 IDs ran as a block of 96, a padded block of 32 with 31 live positions and one plain step, so the weights were packed twice.

Three changes follow. All serve embeddings by default. Generation takes only the passes, up to 16 IDs, because the other two changed generated tokens.

1. **Exact passes for up to 32 IDs.** `Scratch::encode_prompt` uses the multi-position kernels of [SPEC-01](spec-01.md), which read each weight once for up to 16 positions without repacking and equal plain steps bit for bit. The pass ends at the final normalized row, with no snapshot, archive or scores. Its scratch adds 2.8 MB. The code comments priced a speculative pass of 8 at 1.6 plain steps and predicted 58.5 ms for 16. Prediction: 16 IDs in 50 to 60 ms. The limit of 32 was an estimate, and the measurement below confirmed it. Generation stops at 16, where its plain steps end: from 17 IDs `main` runs blocks, whose rounding differs from the passes.
2. **One padded tail.** The rest of a prompt after its full blocks is one block, padded to 32 positions. Prediction: one block's packing saved for most prompt lengths, up to about 200 ms.

3. **FP16 operands from 33 IDs.** The FP16 route began at 257 IDs, although each block pays for its weights there once as well. The device measurement below moved the limit to the first length that the exact passes leave.

Failure conditions: any bit difference between passes and plain steps, a changed generated ID with the merged tail, or a slower median at any measured size.

The merged tail changes which kernel and which CPU share compute the last positions of almost every longer prompt. The [second review](https://github.com/ddonofrio/lwie/pull/31#pullrequestreview-6480460609) therefore asked for equal output and time at long contexts, and for every remainder of 1 to 15 positions.

An encoder that also feeds the MTP head runs 2 to 16 IDs on its former route. The served path runs the prompt before the head starts, so its short prompts take the exact passes. [SPLASH-02](splash-02.md) shares one expansion between neighbouring blocks from 257 IDs, which also removes most of what the merged tail saves there. Its kernels that read packed weights lost and left the code. A product without expansion could still shorten prompts below about 500 IDs.

## Evidence

- Code: [native_model.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/native_model.rs), [speculate.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/speculate.rs) and [prefill.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/prefill.rs)
- Checks and measurement: [short_prompt_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/short_prompt_check.rs)
- 2026-12-23 · Mac mini, Apple M5 Pro, 24 GB, commit `31b17eb` (with multi-token prediction and shared expansions), the final hidden state of a code prompt, median ms of 7 visits:

  | IDs | Former route | Padded tail, FP32 | Padded tail, FP16 | Exact passes |
  | ---: | ---: | ---: | ---: | ---: |
  | 2 | 54.4 | 54.3 | | 28.1 |
  | 8 | 216.6 | 217.1 | | 41.0 |
  | 16 | 433.7 | 433.6 | | 77.9 |
  | 17 | 189.7 | 189.7 | | 105.7 |
  | 32 | 191.1 | 191.3 | | 155.6 |
  | 33 | 191.3 | 191.3 | 180.8 | 183.3 |
  | 48 | 455.9 | 266.0 | 187.4 | 234.1 |
  | 64 | 356.7 | 267.6 | 190.3 | 312.1 |
  | 128 | 515.8 | 430.6 | 209.9 | 679.6 |
  | 192 | 676.8 | 592.5 | 245.7 | 1,010.3 |
  | 256 | 839.6 | 755.8 | 284.2 | |
  | 512 | 513.8 | 453.2 | the same route | |
  | 1,024 | 865.1 | 803.6 | the same route | |
  | 2,900 | 2,046.0 | 2,009.2 | the same route | |

  The lowest cosine similarity with plain steps was 0.99999988, up to 257 IDs. So each length takes the route that won there: exact passes to 32 IDs, FP16 blocks from 33.
- 2026-12-23 · Remainders after complete tiles, 5 visits. After 256 positions, padding took 301 to 303 ms for 1, 4, 8 and 15 live rows, against 303, 336, 397 and 539 ms. So every remainder is padded. After 32 positions with FP32 operands, 1 and 4 rows lost by 45 and 12 ms; no default uses that route.
- 2026-12-23 · Correctness at `31b17eb` and the combination before it: the passes equal plain steps bit for bit, the padded tail keeps the generated IDs up to 52,000 IDs, and the SDK output equals `main` (`bdfc5a6`) over 256 output tokens at 5 to 48,000 prompt tokens, greedy and sampled, with the prediction head.
- 2026-12-23 · Output against `main` over 1,024 tokens, eight prompts of 32 to 256 IDs, greedy and sampled. `main` repeats itself exactly.

  | Commit | Routes of generation | Requests that differ |
  | --- | --- | --- |
  | `31b17eb` | Passes to 32 IDs, padded tail | 1 of 16: 170 IDs sampled, from token 989 |
  | `d4cbd93` | The same and FP16 operands from 33 IDs | 4 of 16: 127 IDs greedy from token 833 and sampled from 243, 205 sampled from 907, 256 sampled from 438 |

  At `31b17eb` eight more requests of 300 to 10,000 IDs equalled `main`. The padded tail is the probable cause at `31b17eb`; it was not isolated.
- 2026-12-23 · Cosine similarity against llama.cpp at `d4cbd93`: at least 0.9999993 at 16, 33, 64, 128, 200, 256 and 512 IDs.
- Raw data: `.build/embeddings-evidence` on the measuring machine.
- 2026-12-23 · Final routes at `a0ad3c1`, with the prediction head: 28 of 28 requests equal `main` in token IDs and bytes, greedy and sampled, for prompts of 2, 5, 8, 13, 16, 17, 32, 48, 63, 96, 127, 170, 205 and 256 IDs and 27,737 output tokens. They include the five that differed before. All 11 device checks pass. The vectors of `hidden` keep a cosine similarity of at least 0.9999995 with the state of a generation prompt at 42 sizes from 17 to 52,000 IDs, and generation is unchanged after each one.
- **Missing.** At `a0ad3c1` no prompt above 256 IDs was compared with `main`. Its block plan there is the one of `main` by code reading.

## History

- 2026-12-23 · Opened from the embeddings measurements, with both changes implemented and unmeasured.
- 2026-12-23 · Merged with multi-token prediction. A new device check follows short prompts with the prediction head and compares the output with plain steps.
- 2026-12-23 · Combined with the shared expansions of SPLASH-02. The padded tail is now one entry of the block list that groups share. The planning and memory layout tests pass on Linux in a copy of the crate; no device check has run.
- 2026-12-23 · Measured on the device. The FP16 route halves the time from 64 to 256 IDs, so it now begins at 33.
- 2026-12-23 · Limited to embeddings. The faster routes changed long answers, and the [output rule](../notes/2026-12-23-splash-output-rule.md) asks for equal tokens. An embedding has an approved tolerance instead.
- 2026-12-23 · Confirmed at `a0ad3c1`. Generation equals `main`, and the embedding routes stay within tolerance.

## Next step

None is required. Reopen it for a route that shortens generation prompts of 17 to 256 IDs with equal tokens, for example a product without weight expansion.
