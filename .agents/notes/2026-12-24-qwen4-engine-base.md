# Build the engine base of Qwen4

[Issue #78](https://github.com/ddonofrio/lwie/issues/78) asked for what every later Qwen4 ticket needs: a Metal layer, the memory plan, the dense weights in device memory and a tool that compares one kernel with the scalar reference on rows of the real model.

The [device layer](../../modules/apple-m5-pro/qwen4/compute/src/metal/mod.rs) is independent of the Qwen3.5 one. Buffers are reference counted and stay in a residency set while they live. A command runs its dispatches together unless a barrier stands between them. The [plan](../../modules/apple-m5-pro/qwen4/compute/README.md#memory-plan) is a pure function, and [the module](../../modules/apple-m5-pro/qwen4/plugin/README.md) reports it after a load. Generation is still refused.

The reference now shows each stage of a pass as it ends. Its recorded run uses the same loop, so both see the same values. The [stage check](../../modules/apple-m5-pro/qwen4/compute/DEVELOPMENT.md#check-a-kernel-on-the-real-model) feeds a kernel with those stages. The first kernel copies the embedding into the four streams.

## A figure of the design

The design counted 2,445,492,224 bytes of dense weights, Splash's figure for its own form of them. The file holds 2,463,085,056 bytes for the same tensors. The buffers of the output head, 16,389,120 bytes, and of the choice of attention blocks, 8,455,168 bytes, had no line. The plan therefore has room for 9,011 expert slots at an empty context and 8,162 at 131,072 tokens, where the design gave 9,034 and 8,185. The design's figures remain as a test and give its counts exactly.

`load` used to be refused by `validate`, which kept the resident model of the host. It now replaces that model with one that cannot generate yet. The module is not part of the [installation](../../docs/install.md), so no installed host meets this.

## What the Mac mini showed

The engine base takes 64 MB beside its buffers, where the plan sets 500 MB aside. With keys and values for 131,072 tokens, 8,167 slots held for ten minutes with swap level. At an empty context 8,866 slots held, and swap grew while 9,016 and 9,265 were filled, although the footprint stayed under its ceiling. The store therefore stops at 8,866 slots, and the unused part of the 500 MB stays free until a larger store holds. [QWEN4-30](../investigations/qwen4-30.md) has the figures.

## Validation and open work

The tests pass on Linux and on Apple silicon, the device tests on the M5 Pro included. On rows of the real model, the stage check accepts the embedding kernel with no difference and rejects the kernel that writes zeros. One device test asks for safe math in both ways that Metal offers, the compile option and the pragma, because the recurrent step has to give equal bits from different kernels. Fast math does change the order on the M5 Pro, and the option alone still fuses a product with its sum.

The cause of the swap during the fill is open. [Issue #108](https://github.com/ddonofrio/lwie/issues/108) holds the work to lift the cap and to size the process. The hold's `--step` option, written for it, has not run on a device yet. A load that reads everything from the SSD is not measured.
