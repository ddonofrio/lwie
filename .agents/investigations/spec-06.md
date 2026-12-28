# SPEC-06 · Do passes of five and six rows at their own width beat paying for eight?

**Status.** Confirmed · **Stage.** Device test · **Scope.** Exact passes of five and six rows, OmniCoder-9B Q8_0 on Apple M5 Pro · **Opened.** 2026-12-28

## Reason

[Issue #254](https://github.com/ddonofrio/lwie/issues/254). Prose with four drafts for each step is the one speed point where LWIE generates slower than llama.cpp in [report v4](../../benchmarks/results/omnicoder-m5-pro-v4/report.md): 37.26 against 40.30 tokens/s at 10,000 tokens. A follow-up of [SPEC-01](spec-01.md) and [SPEC-03](spec-03.md).

## Explanation

| Field | Record |
| --- | --- |
| Observation | A verification on prose takes 51.1 ms in LWIE and 40.3 in llama.cpp. The drafts take 8.7 and 22.8 |
| Mechanism | Four drafts and the anchor are five rows, and the narrowest pass that held them had eight columns. The products take 30.8 ms at four rows and 45.4 at eight, because the arithmetic binds there and not the read of the weights. Competing explanation: LWIE needs 460 verifications where llama.cpp needs 402, since fewer of its drafts are accepted |
| Prediction | The products take 31 to 34 ms at five rows, a verification 38 to 40, and prose 46 to 48 tokens/s with the drafts as they are |
| Limit of the gain | The read of the weights, about 29.7 ms |
| Control | The kernels of 4 and 8 rows in the same process. In whole replies, `main` and llama.cpp in mirrored order |
| Inputs | Every projection of the 32 layers and the vocabulary. The prose, conversation and code requests of report v4 at 10,000 tokens |
| Invariants | Every column keeps the bits of the single-position kernel. Tokens, state and memory stay the same |
| Falsifier | The products of five rows take over 41 ms. Then the pass saves under the 4.5 ms that a tie on prose needs |
| Measurement | `measure_multi_position_projections_in_place`, `measure_whole_passes_by_rows` and whole replies on the [steady testbed](../../benchmarks/steady.md). Only runs with its accepted verdict count |
| Decision | On by default if replies gain over `main` with the same bits, and code is no slower than before. The goal of the issue is prose at least 5% faster than llama.cpp in every pair |

The template of the exact kernels takes any number of positions, so both widths are instances of it. The matrix units keep eight and sixteen columns, and a pass that they run takes eight.

## Evidence

- [The kernels](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_q8.metal), [their shapes](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_q8.rs), [the choice of a width](../../modules/apple-m5-pro/qwen3.5/compute/src/speculate.rs) and [the checks](../../modules/apple-m5-pro/qwen3.5/compute/src/spec_q8_check.rs)
- **Bits of five rows on the Mac, 2026-12-28.** Every column of every projection at 2, 4, 5, 8 and 16 rows equals the single-position kernel: 179,486,720 values, no difference.
- **Products on the Mac, 2026-12-28**, steady testbed, two processes, both accepted. Medians in ms. The five-row column holds the engine's shapes, and the others one shape for all layouts, as `rows:hold`:

| Process | 4 rows | 5 rows | 8 rows | 6 rows, `2:1` | 7 rows, `2:0` |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 30.630 | 31.592 | 45.327 | 40.120 | 57.834 |
| 2 | 30.773 | 31.592 | 45.330 | 40.175 | 57.866 |

  Six rows gain from another shape in each layout: the fastest of each add up to about 34.4 ms. Seven rows cost more than eight in every shape, so a pass of seven rows keeps eight columns.
- **Bits of both widths on the Mac, 2026-12-28.** 210,255,872 values at 2, 4, 5, 6, 8 and 16 rows, no difference. The tokens, scores and state after whole passes of up to eight rows and after their rollback are those of plain steps. So are those of prompts with tails of five and six positions and of joint passes of five and six rows. The drafts of the head in five and six columns are those of each sequence alone.
- **Six rows with its own shapes**, one process, accepted: 34.4 ms, against 45.4 at eight in the same process. Two groups of three positions are slower in every layout.
- **Whole passes on the Mac, 2026-12-28**, with the rollback to one row, two processes, both accepted. The value of the first process, in ms:

| Context | 1 row | 4 | 5 | 6 | 7 | 8 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 30.072 | 34.257 | 35.433 | 38.170 | 48.904 | 48.986 |
| 2,000 | 30.322 | 34.653 | 35.959 | 38.619 | 49.295 | 49.323 |
| 10,000 | 31.393 | 35.775 | 37.025 | 39.709 | 50.504 | 50.611 |

  The second process differs by 0.3% at most. Five rows cost 1.18 to 1.19 plain steps and six 1.27 to 1.28.
- **Replies beside llama.cpp `7b923e60`, 2026-12-28.** Requests of 10,000 tokens and 1,024 more, four drafts for each step, two processes of two visits for each arm in the order `main`, branch, llama.cpp and back. The conversation ran without `main`. Every process was accepted. Tokens/s:

| Case | `main` at `64ad3d7f` | Branch | llama.cpp |
| --- | ---: | ---: | ---: |
| Prose | 37.31 to 37.37 | 47.93 to 47.97 | 40.38 to 40.44 |
| Code | 87.51 to 87.56 | 113.94 to 114.05 | 78.94 to 79.13 |
| Conversation | | 48.30 to 48.32 | 37.44 to 37.45 |

  The branch gives the tokens of `main` on prose and code, with the same 460 and 206 verifications. The conversation leaves the text of llama.cpp at token 770 ([PARITY-01](parity-01.md)), so its times compare different texts.
- **Ordinary load, 2026-12-28**, the policy choosing the drafts, with the same requests. Each case ran four processes in the order `main`, branch, branch, `main`, every one accepted, and gave the same tokens in both arms. Three sessions, each with its own `main`. Tokens/s over the whole reply:

| Estimate of acceptance | Case | `main` at `64ad3d7f` | Branch |
| --- | --- | ---: | ---: |
| Moves 15%, as in `main` | Prose | 48.88 to 48.97 | 48.37 to 48.52 |
| Moves 15%, as in `main` | Conversation | 48.77 to 48.79 | 48.81 to 48.88 |
| Moves 15%, as in `main` | Code | 121.81 to 122.15 | 124.02 to 124.19 |
| Moves 5% | Prose | 48.90 to 48.97 | 49.79 to 49.83 |
| Moves 5% | Conversation | 48.73 to 48.79 | 49.34 to 49.45 |
| Moves 5% | Code | 121.83 to 122.19 | 122.17 to 122.48 |
| **From 15% to 5%, the default** | Prose | 48.27 to 48.91 | 49.65 to 49.76 |
| **From 15% to 5%, the default** | Conversation | 48.02 to 48.78 | 49.27 to 49.34 |
| **From 15% to 5%, the default** | Code | 120.88 to 122.13 | 122.33 to 123.89 |

- **The start of the same replies**, time from the first token in ms, second visit of each process. The estimate that moves 5% from the start lost about 11% on code at 64 tokens. The default is level there:

| Case | Arm | 64 tokens | 128 | 256 |
| --- | --- | ---: | ---: | ---: |
| Code | `main` | 654 to 663 | 1,154 to 1,163 | 2,154 to 2,164 |
| Code | Branch | 655 to 658 | 1,157 to 1,159 | 2,146 to 2,147 |
| Prose | `main` | 1,364 to 1,397 | 3,029 to 3,083 | 5,595 to 5,677 |
| Prose | Branch | 1,348 to 1,395 | 2,945 to 2,992 | 5,449 to 5,496 |
| Conversation | `main` | 1,438 to 1,460 | 2,808 to 2,846 | 5,565 to 5,645 |
| Conversation | Branch | 1,455 to 1,480 | 2,822 to 2,845 | 5,641 to 5,664 |

  The first visits on code vary more at 64 tokens in both arms: 700 and 741 ms for `main`, 690 and 755 for the branch.
- **Cause of the loss on prose.** Three to five drafts rate within a few percent of each other there. The estimate of acceptance moved 15% with each judged draft, so chance hits asked for four or five where they do not pay, and the cheaper pass of five rows made those counts win the choice more often. The price of a draft was also read once for each reply, while a window over the full vocabulary costs three times as much. The loop of a lone request (`stream_mtp`) now reads the price before each choice. Its estimate of the head's drafts starts at 15% and moves by the inverse of the drafts judged, as a mean does, until it settles at 5%.
- **Open.** Several requests at once keep their estimate and take the new widths and costs. This record has no measurement of them.

## History

- 2026-12-28 · **Confirmed.** An estimate that starts at 15% and settles at 5% gains over `main` on the three whole replies and keeps the speed of code at 64 and 128 tokens.
- 2026-12-28 · An estimate that moves 5% gains on prose and the conversation, but code takes 11% longer to its first 64 tokens.
- 2026-12-28 · A first correction went into the loop of several requests, so its run measured the branch without it.
- 2026-12-28 · The ordinary load on prose loses 1% with the policy of `main`.
- 2026-12-28 · With four drafts for each step, prose generates about 18% faster than llama.cpp and 28% faster than `main`, with the same tokens.
- 2026-12-28 · The products of five rows take 31.6 ms, 13.7 less than at eight. The falsifier did not occur.
- 2026-12-28 · Opened.

## Next step

LWIE still has fewer drafts accepted for each verification than llama.cpp, 1.23 against 1.54 on prose. [Issue #254](https://github.com/ddonofrio/lwie/issues/254) names the two differences and the counts that decide them, which `accepted_drafts_by_prompt_mode_and_vocabulary` makes.
