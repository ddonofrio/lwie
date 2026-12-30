# Read long contexts with the matrix units in sessions with a head

## Problem

A Qwen3.5 session with a prediction head kept the exact chunked attention reader. A pass of several rows reads the caches once for each row there, so drafted replies lost most of their speed at long contexts ([issue #63](https://github.com/ddonofrio/lwie/issues/63)).

## Change

With a head and `attention_matrix=auto`, every row that sees 3,000 positions or more takes the FP16 matrix reader, in plain steps and in passes. Drafted replies of 1,024 tokens take 4% to 5% less time at 10,000 tokens, 16% less at 50,000 and 26% less at 100,000 ([ATTN-04](../investigations/attn-04.md)). Sessions without a head and explicit settings stay as they were.

The kernels of the reader sum the softmax weights in one order at every width now. Before, a pass of three rows or more parted from plain steps in the last bits. Requests that run together and sessions without a head use the same kernels for such passes, so their last bits change too.

The loop of ordinary requests now prices a pass by the reader that the session uses. Before, it priced sessions with a head as if the matrix reader ran from 2,048 positions ([issue #327](https://github.com/ddonofrio/lwie/issues/327)).

## Risk

A drafted reply equals the plain steps of its session bit for bit, checked at ten lengths from 1,000 to 100,000 tokens. The last bits of a default session differ from those of the exact reader from 3,000 positions on, so a near tie can go another way than before. Of 7 sampled replies 3 part (tokens 459, 504 and 598), and of 38 greedy replies to one request none does. With several prose requests at once 6 of 14 greedy replies part ([ATTN-04](../investigations/attn-04.md)). Against llama.cpp's logits the odds of both readers are level for one request from 3,000 to 100,000 tokens and for 2 to 8 at once ([issue #311](https://github.com/ddonofrio/lwie/issues/311)). `attention_matrix=off` restores the exact reader.

## Validation

Unit tests of the choice and a type check for macOS, on Linux. On a Mac, `hidden_state_and_drafts_share_a_session_with_a_head` compares drafted replies with plain steps under the new choice, up to 4,097 tokens of prompt. `matrix_shapes_bits_and_step_times` compares the bits of every width.

## Open

The maintainer approved the change on 29 December 2026, when one of three replies was known to part. The device tests on the M5 Pro at the final commit come before the merge.
