# Add the attention of Qwen4 over int8 keys and values

[Issue #82](https://github.com/ddonofrio/lwie/issues/82) asked for the attention of the ten attention blocks while every token is attended, for the rows of a tree.

[Three kernels](../../modules/apple-m5-pro/qwen4/compute/src/attention.metal) store the rows of a pass, attend to them and keep the path that the host accepts. [The note](../../modules/apple-m5-pro/qwen4/attention.md) holds the layout and the choices. The four products of the inputs and the output product belong to issue #79, and the choice of 512 blocks past 2,051 tokens to issue #92.

The reference gained `Reference::attention_with_stored`, which also gives the keys and values that it stored, and `Reference::multiply` became public. Both serve the stage check.

## Validation and open work

The tests of the rows pass on Linux, and the code for the Mac passes Clippy there. The kernel source ran in an emulation of the 32 lanes on the CPU, where every stored value equals the scalar one and each row of a tree has the bits of its plain step. The emulation does not replace the device. [QWEN4-34](../investigations/qwen4-34.md) holds the check on the real model and the times, both pending.
