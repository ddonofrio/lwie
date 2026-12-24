# Build the Qwen4 expert step

[Issue #84](https://github.com/ddonofrio/lwie/issues/84) asked for the expert step of a block: routing on the device, the wait for an expert that is not in memory, and the two passes. [The guide](../../modules/apple-m5-pro/qwen4/expert-store.md#the-expert-step) describes the result.

## Choices

- **Three dispatches.** The last threadgroup of the router product also chooses the experts, and the last one of each part of down also adds the outputs into the streams. An option keeps both as dispatches of their own, to measure it.
- **The wait inside the pass.** The issue describes a dispatch that waits between the route and the passes. Here the threadgroups of the missing expert wait, so the resident ones run meanwhile. They rearrange the expert into its slot and then multiply. Computing it in the order of the file, the cheapest way in [QWEN4-25](../investigations/qwen4-25.md), gained nothing here and changed the bits of a row.
- **One dispatch for both products where nothing is missing.** It is 0.2 to 0.5 ms faster there. With many misses it is slower, so those blocks take two passes with the same arithmetic, and a row gets the same bits either way. As an option, the missing experts have a dispatch of their own beside the resident ones. In a single one their waiting threadgroups would come before the resident products of down.
- **A pass is lost whole.** The issue asks to fall back to the host step for a block whose wait reaches its bound. Later blocks are already in the same command, so the step reports the whole pass as lost and the caller runs it again with host steps.
- **Guesses for each row.** The design asks the route for one guess a block, summed over the rows. It writes those of each row, so that [issue #107](https://github.com/ddonofrio/lwie/issues/107) can weigh the rows and compare rules without another kernel. A macro leaves them out by default.
- **Two tests at load.** A step takes the waiting kernels only after they have seen a write of the host and the bytes that it rewrote during the wait. Otherwise it takes host steps and keeps the reason.

The convert kernels and the output type of [the expert pass](../../modules/apple-m5-pro/qwen4/compute/src/expert_pass.metal) became templates and a macro, so that both sources share them. The expert store gained a call for each expert that arrives, and the way back when one never does.

## Validation and open work

The device test passes on the M5 Pro, and the step agrees with the reference on 4,096 rows of the real model. That check has to run once more, because the kernels changed after it. [QWEN4-36](../investigations/qwen4-36.md) has the times. SDK `info` cannot name the mechanism before the module has an engine.
