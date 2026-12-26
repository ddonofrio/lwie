# Write forms that may bring the Qwen4 expert products closer to the bandwidth

Issue [#130](https://github.com/ddonofrio/lwie/issues/130) asks what separates LWIE's chained expert pass from Splash's from three rows. Reading both kernels side by side gave eight differences or ideas. [The kernel](../../modules/apple-m5-pro/qwen4/compute/src/expert_pass.metal) got a macro for each that needs one. [The expert pass note](../../modules/apple-m5-pro/qwen4/expert-pass.md#what-may-close-the-gap) lists them, and [QWEN4-67](../investigations/qwen4-67.md) holds the prediction written before any run.

## Decisions

- One macro changes one thing, so the device can tell which of them counts. Two arms join them.
- Forms that keep the bits come before those that round apart, because they need no fidelity run.
- The shared expert in tiles has the bytes of the file, so [its rearrangement](../../modules/apple-m5-pro/qwen4/compute/src/expert.rs) works in place and takes no memory.
- The expert step takes the forms through `Form` in [its options](../../modules/apple-m5-pro/qwen4/compute/src/expert_step/device.rs), so that a winner is switched on in one place.

- The engine decides, not the kernel alone. `ahead` loses alone from 3 rows on and wins in whole passes, because other kernels run between two blocks there. `verify_pass experts` therefore gives every form the same pass.
- The default has the four winners. `rounded` changes bits and went on after its fidelity run at 1, 2, 4 and 8 rows. The two losers are out of the kernel. `tiled_shared` loses at one row only, so it is a switch until a kernel for one row is tried.
- On chips other than the M5 Pro the output rows in BF16 lie in memory as whole numbers, as the hidden rows do, because an Apple M1 hangs in kernels with BF16 in coherent memory.

## Validation and open work

[A test](../../modules/apple-m5-pro/qwen4/compute/tests/expert_forms.rs) compares the bits of each form with the plain kernel at 1, 2, 3 and 8 rows. It passed on the M5 Pro. [The test of the step](../../modules/apple-m5-pro/qwen4/compute/tests/expert_step.rs) does so with experts missing and present. [The results](../../benchmarks/results/qwen4-expert-forms/README.md) hold two runs in whole passes, the last on top of the later router, mixes and dense products.
- The engine's test on the small model now allows a root mean square of 2e-2, and ten times that for one value, in place of 1e-2. GitHub's Mac had passed the old cap with one value of 1.0e-1. The cause is the rounding and not a kernel. The scalar reference with the same BF16 rounding of the experts' inputs, hidden rows and outputs gives 1.1e-1 at the same place. Over 40 texts of 14 tokens, 13 go past the old cap of a single value and 7 past the old root mean square. The largest figures are 1.2e-2 and 1.9e-1. Another token in the text gives 7.7e-1 and 12, so the test still tells a wrong pass.
