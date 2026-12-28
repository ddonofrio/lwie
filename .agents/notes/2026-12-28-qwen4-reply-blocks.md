# Choose the blocks of a long Qwen4 reply with fewer reads

Past 2,051 tokens each row of a reply attends to its best 512 blocks of four tokens. Passes of a reply now find the same blocks with the reads that prompts use, wherever that is faster: from 24,000 tokens on with two or three rows, from 8,000 with four or five, and from 6,000 with six or more. At 129,000 tokens a pass takes 0.40 to 0.59 ms less with two to eight rows, 2.5% to 3.0%. Passes were timed, not replies. [QWEN4-96](../investigations/qwen4-96.md) has the times and the forms that lost.

- `scoring_for` in the choice of blocks holds the limits. `few` is a pipeline of its own for passes of up to four rows.
- The recurrent step uses its shorter code at exactly four rows, where it saves 0.02 to 0.03 ms. It loses at one and at sixteen.
- `Engine::exchange_choice` and `long_context --scorings` compare the ways to choose inside one process.
