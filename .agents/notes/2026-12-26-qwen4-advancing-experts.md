# Three forms of a Qwen4 prompt's routed experts, off until they are timed

[QWEN4-90](../investigations/qwen4-90.md) looks for the time that the routed experts of a long prompt can still save with the same bits.

- `advance` in the name of an `ExpertForm`: a lane finds its place in a matrix once and then adds to it.
- `eights` in the same name: the sum loads eight outputs at once.
- `Forms::ONE_SUM`, `+one_sum` in an arm: a block adds its experts once, after the last part.

All are off. They join the default once they win under [the rule for timing](../../benchmarks/steady.md).
