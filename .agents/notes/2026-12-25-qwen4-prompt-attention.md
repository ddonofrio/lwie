# Attend from tiles of rows in a Qwen4 prompt, without stored scores

Date: 2026-12-25

The attention of a prompt wrote six bytes for each head and entry and read them again, in three kernels ([issue #177](https://github.com/ddonofrio/lwie/issues/177)). One kernel now scores, weighs and adds for a tile of rows. A prompt of 32,000 tokens takes 8.8% less time to its first token ([QWEN4-84](../investigations/qwen4-84.md)).

- **The control had to be the old kernels with the new stored order.** With values in runs of 32, part of the gain would have been counted twice. That order was not decided in time, so the kernel went to main without it and was timed again against main.
- **Joined lists win now.** They lost before because their kernel was slow, not because of their length. Two rows with one list balance the loads against the products that a mask throws away.
- **A row's bits do not depend on its neighbors**, because only a row whose own weight outgrows FP16 takes a new reference. A joined list still changes the order of a row's sums, and at 4,000 tokens that was enough to change a first token with a clear margin. The usual gate has no text past 2,051 tokens, so a form of the lists needs the fidelity of long texts.
- **The kernel assumes where a lane's elements of a matrix operand lie**, as the forms of the experts do. The device test compares every row with plain steps, so another layout fails it.
