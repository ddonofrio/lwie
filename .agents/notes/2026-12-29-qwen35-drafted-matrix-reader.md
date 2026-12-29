# Read long contexts with the matrix units in sessions with a head

## Problem

A Qwen3.5 session with a prediction head kept the exact chunked attention reader. A pass of several rows reads the caches once for each row there, so drafted replies lost most of their speed at long contexts ([issue #63](https://github.com/ddonofrio/lwie/issues/63)).

## Change

With a head and `attention_matrix=auto`, every row that sees 3,000 positions or more takes the FP16 matrix reader, in plain steps and in passes. Drafted replies of 1,024 tokens take 4% to 5% less time at 10,000 tokens, 16% less at 50,000 and 26% less at 100,000 ([ATTN-04](../investigations/attn-04.md)). Sessions without a head and explicit settings stay as they were.

The kernels of the reader sum the softmax weights in one order at every width now. Before, a pass of three rows or more parted from plain steps in the last bits. Requests that run together and sessions without a head use the same kernels for such passes, so their last bits change too.

## Risk

A drafted reply equals the plain steps of its session bit for bit, checked at ten lengths from 1,000 to 100,000 tokens. The last bits of a default session differ from those of the exact reader from 3,000 positions on, so a near tie could go another way than before. All 1,024 tokens were equal in seven greedy replies. `attention_matrix=off` restores the exact reader.

## Validation

Unit tests of the choice and a type check for macOS, on Linux. On a Mac, `hidden_state_and_drafts_share_a_session_with_a_head` compares drafted replies with plain steps under the new choice, up to 4,097 tokens of prompt. `matrix_shapes_bits_and_step_times` compares the bits of every width.

## Open

Two requests together, the stored replies of the benchmark series and one seeded sampled pair with the reader on, and the maintainer's approval of the changed last bits.
