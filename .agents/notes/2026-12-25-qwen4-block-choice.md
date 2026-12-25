# Score the blocks of a long Qwen4 context faster, with the same blocks chosen

Date: 2026-12-25

Past 2,051 tokens a row chooses 512 blocks by an exact score, and at 32,000 tokens those scores took more than all the rest of the attention ([issue #148](https://github.com/ddonofrio/lwie/issues/148)). A lane held a whole key and read every query from the memory of its group. Now a lane computes one of the 16 partial sums of the reference and holds its eighth of the queries in registers.

The scores take 0.11 ms a pass at 1 row and 0.59 at 8, against 0.46 and 3.09, measured on the Mac mini at 32,000 tokens. A second turn took 0.93 at 8 rows, for a reason that is still open. The order of the sums is the reference's, so the bits and the blocks are the same. A shorter selection was tried and won nothing, but only with equal scores everywhere, so it has to be timed again. [QWEN4-64](../investigations/qwen4-64.md) holds the times. The version moves to `0.30.0-alpha`.
