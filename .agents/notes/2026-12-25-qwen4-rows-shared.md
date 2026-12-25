# Share the rows of a pass among the threadgroups of the Qwen4 expert step

The runs of [QWEN4-56](../investigations/qwen4-56.md) shorten what a further row costs in the route and in the sum ([issue #130](https://github.com/ddonofrio/lwie/issues/130)).

## Decisions

- **Three forms are the default together:** each row goes into its streams once its last expert has ended, the router product has threadgroups for each four rows, and it adds the lanes of four rows in one reduction. They take 0.09 ms off the 40 blocks at 4 rows, 0.56 at 8 and 1.68 at 16, and change no bit.
- **Each acts only where it can gain.** Passes of one and two rows run kernels compiled with the former sum, and slices start at five rows.
- **A row that no threadgroup adds is an error.** `finish` checks that every count is back at zero.
- **`Sharing::NONE` stays** as the control of the timing program and of the device test.
- **A block can leave a plain row, and does not by default.** That gained as much as adding each row alone, and little on top of it. The choice is in `Operands`, because a pass needs both forms if the n-gram stage reads the streams.

## Validation

With every form the device test and the check on the real model passed on the Mac mini, before one and two rows had kernels of their own. That change ran in the Linux emulation of the device.

## Open work

The device test on the Mac mini for the final code, all three forms with missing experts, and a shorter choice of the experts.
