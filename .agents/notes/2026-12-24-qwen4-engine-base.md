# Build the engine base of Qwen4

[Issue #78](https://github.com/ddonofrio/lwie/issues/78) asked for what every later Qwen4 ticket needs: a Metal layer, the memory plan, the dense weights in device memory and a tool that compares one kernel with the scalar reference on rows of the real model.

The [device layer](../../modules/apple-m5-pro/qwen4/compute/src/metal/mod.rs) is independent of the Qwen3.5 one. Buffers are reference counted and stay in a residency set while they live. A command runs its dispatches together unless a barrier stands between them. The [plan](../../modules/apple-m5-pro/qwen4/compute/README.md#memory-plan) is a pure function, and [the module](../../modules/apple-m5-pro/qwen4/plugin/README.md) reports it after a load. Generation is still refused.

The reference now shows each stage of a pass as it ends. Its recorded run uses the same loop, so both see the same values. The [stage check](../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#check-a-kernel-on-the-real-model) feeds a kernel with those stages. The first kernel copies the embedding into the four streams.

## A figure of the design

The design counted 2,445,492,224 bytes of dense weights, Splash's figure for its own form of them. The file holds 2,463,085,056 bytes for the same tensors. The buffers of the output head, 16,389,120 bytes, had no line. The plan therefore gives 9,016 expert slots at an empty context and 8,167 at 131,072 tokens, where the design gave 9,034 and 8,185. The design's figures remain as a test and give its counts exactly.

`load` used to be refused by `validate`, which kept the resident model of the host. It now replaces that model with one that cannot generate yet. The module is not part of the [installation](../../docs/install.md), so no installed host meets this.

## Validation and open work

The tests of the plan, the placement, the file reads and the comparison pass on Linux. The kernel and the device layer have tests that run on Apple silicon. One of them asks for safe math in both ways that Metal offers, the compile option and the pragma, because the recurrent step has to give equal bits from different kernels. [QWEN4-30](../investigations/qwen4-30.md) holds the measurements on the Mac mini.
