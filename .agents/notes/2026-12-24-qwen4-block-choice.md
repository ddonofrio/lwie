# Choose 512 blocks in long Qwen4 contexts

[Issue #92](https://github.com/ddonofrio/lwie/issues/92) asked for the attention past 2,051 tokens, where a row attends to the 512 blocks of four tokens that its index scores highest. This change is its first part.

- [Two kernels](../../modules/apple-m5-pro/qwen4/compute/src/attention/choice.metal) score the blocks and list the best 512, for the rows of a tree and for rows of a prompt. [The attention](../../modules/apple-m5-pro/qwen4/compute/src/attention.metal) compiles in a second form that reads the listed blocks from any extent.
- The reference has a third way to keep keys and values, `KeyValues::Int8Bf16`, which also rounds the index keys to BF16 as the engine stores them. The stage check of the attention compares with it, and reports how often the rounding changes the choice.
- A view gives its address on the device, as in the branch of issue #83, because a kernel cannot bind the 32 extents of a full context.

[The note](../../modules/apple-m5-pro/qwen4/attention.md#past-2051-tokens) holds the design.

## Validation and open work

The tests that need no device pass on Linux, and the code for the Mac passes Clippy there. The kernels ran in an emulation of the lanes on the CPU, where every choice equals the scalar one. The emulation does not replace the device. [QWEN4-44](../investigations/qwen4-44.md) holds what the Mac has to show. The memory that the expert store hands over waits for issues #83 and #91.
