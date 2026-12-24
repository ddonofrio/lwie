# Build the recurrent step of Qwen4

[Issue #81](https://github.com/ddonofrio/lwie/issues/81) asked for the step that checks the rows of a tree and reads and writes the recurrent state once a cycle. [The note of the step](../../modules/apple-m5-pro/qwen4/recurrent-step.md) explains it.

The host plans each pass and the kernel follows the plan. The plan is tested with lists of tokens in place of states, and a scalar emulation runs it on the tiny model of the reference. The reference now also gives the products and the gated rows of a recurrent block, so a check can compare the step without its output matrix.

A row's output needs no updated state, so rows that nothing follows cost two products. The kept rows can also wait for several passes before the state is written, which Splash does not do.

## Validation and open work

The emulated steps equal the reference within 1e-5. Chains and random trees equal plain steps bit for bit, in their outputs and in the state. The kernel source passed the same tests on Linux, compiled as C++ with stand-ins for Metal's functions. That does not replace the device.

[QWEN4-33](../investigations/qwen4-33.md) and [QWEN4-48](../investigations/qwen4-48.md) hold the measurements on the Mac mini.
