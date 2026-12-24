# Write forms that may bring the Qwen4 expert products closer to the bandwidth

Issue [#130](https://github.com/ddonofrio/lwie/issues/130) asks what separates LWIE's chained expert pass from Splash's from three rows. Reading both kernels side by side gave eight differences or ideas. [The kernel](../../modules/apple-m5-pro/qwen4/compute/src/expert_pass.metal) now has a macro for each that needs one, all off. [The expert pass note](../../modules/apple-m5-pro/qwen4/expert-pass.md#what-may-close-the-gap) lists them, and [QWEN4-58](../investigations/qwen4-58.md) holds the prediction written before any run.

## Decisions

- One macro changes one thing, so the device can tell which of them counts. Two arms join them.
- Forms that keep the bits come before those that round apart, because they need no fidelity run.
- The shared expert in tiles has the bytes of the file, so [its rearrangement](../../modules/apple-m5-pro/qwen4/compute/src/expert.rs) works in place and takes no memory.
- The expert step takes the forms through `Form` in [its options](../../modules/apple-m5-pro/qwen4/compute/src/expert_step/device.rs), so that a winner is switched on in one place.

## Validation and open work

[A test](../../modules/apple-m5-pro/qwen4/compute/tests/expert_forms.rs) compares the bits of each form with the chosen kernel at 1, 2, 3 and 8 rows, and [the test of the step](../../modules/apple-m5-pro/qwen4/compute/tests/expert_step.rs) does so with experts missing and present. Both ran in the CPU emulation of the kernels only. Nothing has run on the Mac, so no gain is known.
