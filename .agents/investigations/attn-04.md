# ATTN-04 · Can a session with a head read attention by the matrix units in every step?

**Status.** Open · **Stage.** Device test · **Scope.** Qwen3.5 (OmniCoder 9B Q8_0) on Apple M5 Pro, plain steps and passes of one sequence up to 100,000 positions · **Opened.** 2026-12-29

## Reason

[Issue #63](https://github.com/ddonofrio/lwie/issues/63). Sessions with a prediction head left the matrix reader of [ATTN-02](attn-02.md), because plain steps used another arithmetic than passes and a reply then changed with speculation ([SPLASH-04](splash-04.md)). The exact reader that shares its reads lost ([ATTN-03](attn-03.md)).

## Explanation

| Field | Record |
| --- | --- |
| Observation | A pass of five rows at 100,000 positions takes 49.6 ms with the matrix reader and 68.8 with the split one. At 10,000 it takes 36.1 and 37.7 |
| Mechanism | `MatrixReader::From(2048)` gives every row past 2,048 positions to the matrix reader, in a plain step too. The choice then follows the position alone, so a token gets the same arithmetic however it was reached |
| What may break it | The kernels have 8, 16 or 32 query rows. If their size changes a bit, a plain step and a pass differ again |
| Fidelity | Queries and softmax weights are rounded to FP16 and every sum is FP32. The comment of the kernel states that llama.cpp rounds its queries so too, which was not checked here. Several requests at once already use this reader |
| Prediction | Equal bits between steps and passes. Fixed-depth MTP at 50,000 tokens generates 15% to 20% faster and at 10,000 about 3%. A plain step costs the same within 1% |
| Falsifier | A reply with speculation differs from plain steps with the same reader, or a plain step takes over 1% longer |
| Measurement | `one_reader_for_steps_and_passes` and `replies_by_attention_reader`, by [run.sh](https://github.com/ddonofrio/lwie/blob/claude/project-thread-nj20oc/benchmarks/results/beta-forms/run.sh) `readers` and `replies` |
| Decision | If both hold, sessions with a head take it from the length where a pass gains and no step loses. Its replies may part from the split reader's at a near tie, so their agreement is reported beside the times |

## Evidence

- Code: `MatrixReader::drafted` in [attention_dispatch.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_dispatch.rs), chosen by [the plugin](../../modules/apple-m5-pro/qwen3.5/plugin/src/metal.rs) for `attention_matrix=auto` with a head
- Checks: `one_reader_for_steps_and_passes` and `attention_rows_pass_times` in [attention_rows_check.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/attention_rows_check.rs), `replies_by_attention_reader` in [fixed_mtp.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/fixed_mtp.rs)
- [Figures](https://github.com/ddonofrio/lwie/issues/63#issuecomment-8195103738) and [raw lines](https://github.com/ddonofrio/lwie/tree/claude/project-thread-nj20oc/benchmarks/results/beta-forms/raw) (`replies-*`, `rows-*`, `one-reader-*`): Mac mini with M5 Pro, 2026-12-29, steady testbed, every process accepted at 1,620 MHz

**Whole replies** of 1,024 tokens, temperature 0, fixed depth, `context:16384`, seconds after the first token:

| Prompt | Plain, split | Plain, matrix | Drafted, split | Drafted, matrix | Drafted, less |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose, 10,000 | 32.303 | 32.089 | 21.573 | 20.518 | 4.9% |
| Conversation, 10,000 | 32.286 | 32.099 | 21.303 | 20.364 | 4.4% |
| Code, 10,000 | 32.102 | 32.147 | 8.985 | 8.618 | 4.1% |
| Prose that ends in code, 10,000 | 32.172 | 32.161 | 8.987 | 8.613 | 4.2% |
| Conversation that ends in code, 10,000 | 32.110 | 32.137 | 8.979 | 8.607 | 4.1% |
| Code, 50,000 | 37.400 | 37.258 | 11.768 | 9.910 | 15.8% |
| Code, 100,000 | 44.190 | 43.542 | 15.366 | 11.403 | 25.8% |

**Tokens.** In each prompt the four replies are equal, with the same number of verifications. Five prompts have a stored reply of llama.cpp. Four equal it with both readers, and the conversation leaves it at token 770 with both.

**Bits.** The prediction of equal bits was wrong for the kernel of these runs. 56 of 64 states differed between plain steps and a pass of 3 rows or more, and none at 2. The first choices were equal at every width. With the split reader every state is equal.

**Where it starts.** Median ms, split to matrix:

| Positions | Plain step | 2 rows | 4 rows | 5 rows | 8 rows |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 30.493 to 30.796 | | | 34.64 to 34.81 | |
| 2,048 | 30.403 to 30.626 | 32.443 to 32.459 | 33.780 to 33.549 | 34.995 to 34.896 | 48.813 to 48.447 |
| 3,000 | | 32.662 to 32.519 | 34.125 to 33.631 | 35.327 to 34.985 | 49.378 to 48.508 |
| 4,000 | 31.148 to 31.133 | 32.800 to 32.628 | 34.404 to 33.734 | 35.706 to 35.028 | 49.898 to 48.618 |
| 10,000 | 31.818 to 31.879 | 33.885 to 33.425 | 36.172 to 34.666 | 37.743 to 36.078 | 52.719 to 49.573 |
| 50,000 | 36.958 to 36.847 | 40.672 to 38.592 | 47.677 to 39.922 | 51.173 to 42.086 | 72.636 to 56.100 |
| 100,000 | 43.741 to 43.159 | 49.258 to 44.816 | 62.384 to 46.383 | 68.756 to 49.634 | 98.486 to 64.083 |

3,000 is the shortest timed length at which no width loses. The replies ran with the reader from 2,048 positions, which gives the same choice in prompts of 10,000 and more.

**The cause.** A thread holds 4, 8 or 16 of the 64 keys of a group when the kernel has 8, 16 or 32 query rows, and it added the softmax weights of its own keys before the threads were joined. So the width set the order of an FP32 sum. The kernel now adds four keys in turn and joins neighbours in pairs at every width, in safe math. `matrix_shapes_bits_and_step_times` compares the widths. The replies and times above are of the kernel before.

**With the new sum** ([figures](https://github.com/ddonofrio/lwie/issues/63#issuecomment-8196452062), raw lines `ordered-*`, 19 processes, all accepted):

- **Bits.** After ten lengths from 1,000 to 100,000 tokens no state differs between plain steps and passes of 1 to 8 rows, also where a pass crosses a border between key blocks.
- **Passes.** The new sum moves a median by at most 0.3%, in both directions. A pass of 5 rows takes 35.004 ms at 3,000 tokens, 36.002 at 10,000 and 49.670 at 100,000, against 35.405, 37.689 and 68.711 with the split reader.
- **A plain step** takes 0.4% more at 3,000 tokens, 0.4% less at 50,000 and 1.5% less at 100,000.
- **Drafted replies** take 4.4% less time at 10,000 tokens (conversation), 15.6% at 50,000 and 25.5% at 100,000 (code). Each equals its plain reply.

[The review](https://github.com/ddonofrio/lwie/issues/63#issuecomment-8196782810) finds this sufficient for sessions with a head, by position alone. Sessions without one keep their choice, because a reply of plain steps would pay up to 1.0% below about 50,000 tokens.

**A reply that changes.** With the reader on, one of three code requests of SPLASH-04 (9,313 prompt tokens, seed 7) leaves the reply of the exact reader at output token 459, in [three processes](https://github.com/ddonofrio/lwie/issues/63#issuecomment-8197729205). The same build with the reader off keeps the reply. The greedy request and seed 8 keep theirs with either reader. Of 7 sampled replies 3 part (tokens 459, 504 and 598), and of 38 greedy replies to one request none does, from 10,000 to 110,000 tokens ([the count](https://github.com/ddonofrio/lwie/issues/63#issuecomment-8199903204)). Drafted replies equal the plain ones of the same reader in all 9 cases that ran both. In joint passes 6 of 14 greedy prose replies part as well, and [a pair in one build](https://github.com/ddonofrio/lwie/issues/311#issuecomment-8200727788) shows that the reader is the cause. With the exact reader such a reply already changes with the number of requests, in 3 of 4 cases between 4 and 8. No fidelity score of the parted replies exists yet ([issue #311](https://github.com/ddonofrio/lwie/issues/311)).

**What the ordinary loop pays for a pass** ([issue #327](https://github.com/ddonofrio/lwie/issues/327)). The loop chooses how many tokens to draft from the cost of the reads. It took the reader from an environment variable and not from the session: with a head, the exact reader ran at the price of the matrix one from 2,048 positions. `Readers` now carries the session's own choice to the price. The table fits the passes above: it adds 7.5 ms for five rows at 50,000 positions and 15.0 at 100,000, where 42.1 and 49.6 ms stand against 34.6 at short context. By this arithmetic the choice changes in long contexts and for uncertain drafts. At 100,000 positions and 70% acceptance the loop drafts 4 tokens with the matrix reader and 3 with the exact one, and at 90% it drafts 5 with both.

- **Missing.** The fidelity of the parted replies, and the adaptive loop of ordinary requests with the row costs of this reader. Prose and conversation above 10,000 tokens were not run.

## History

- 2026-12-29 · Opened before the first run.
- 2026-12-29 · Timed. The reader wins, and its bits part from those of plain steps from three rows on.
- 2026-12-29 · One order of the sum for every width gives equal bits, at ten lengths up to 100,000 tokens, and keeps the times. The review accepts the reader for sessions with a head, and it goes on there from 3,000 positions.
- 2026-12-29 · A sampled reply changes at a near tie. The first approval had assumed unchanged replies, so it was withdrawn and the reader taken out.
- 2026-12-29 · At 20:51 (Madrid) the maintainer decided, knowing that case, to switch the reader on as it is, with a head from 3,000 positions. A sampled reply may differ at a near tie. This is the approval that rule 3 of [AGENTS.md](../../AGENTS.md) asks for.
- 2026-12-29 · The price of a pass follows the reader of the session.
- 2026-12-29 · The merge waits for the fidelity run, by [a rule fixed before it](https://github.com/ddonofrio/lwie/issues/311#issuecomment-8200771223). The project's coordinator set it, by delegation of the maintainer.
- 2026-12-29 · The count is complete for one request: 3 of 7 sampled replies part and no greedy one. The maintainer's decision was taken when 1 of 3 was known.

## Next step

The device tests on the M5 Pro at the final commit, before the merge. Then ordinary requests at 10,000, 50,000 and 100,000 tokens, with the depths they choose and their memory. The fidelity run of issue #311 also comes before the merge. It compares both readers with llama.cpp's logits, for one request and for joint ones. Where the 95% interval of the difference lies wholly on the worse side at any length, the reader comes out or gets a narrower condition. [ATTN-05](attn-05.md) looks for a reader that changes none.
