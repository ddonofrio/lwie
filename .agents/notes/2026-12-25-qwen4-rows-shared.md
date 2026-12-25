# Share the rows of a pass among the threadgroups of the Qwen4 expert step

The runs of [QWEN4-56](../investigations/qwen4-56.md) shorten what a further row costs in the route and in the sum ([issue #130](https://github.com/ddonofrio/lwie/issues/130)).

## Decisions

- **Three forms are the default together:** each row goes into its streams once its last expert has ended, the router product has threadgroups for each four rows, and it adds the lanes of four rows in one reduction. They take 0.05 to 0.09 ms off the 40 blocks at 4 rows, 0.56 to 0.59 at 8 and 1.61 to 1.68 at 16, and change no bit. With experts missing they keep 0.6 ms at 8 rows and 1.85 at 16.
- **The router product has 64 threadgroups in all**, and not 16 for each slice, for up to eight rows. That takes 0.075 ms off at 4 rows. More than 64 loses.
- **Each acts only where it can gain.** Passes of one and two rows run kernels compiled with the former sum, and slices start at five rows.
- **A row that no threadgroup adds is an error.** `finish` checks that every count is back at zero.
- **`Sharing::NONE` stays** as the control of the timing program and of the device test.
- **A block can leave a plain row, and does not by default.** That gained as much as adding each row alone, and little on top of it. The choice is in `Operands`, because a pass needs both forms if the n-gram stage reads the streams.

## Validation

The device test of the final code and the check on the real model pass on the Mac mini. The test passed there with 16, 32 and 64 threadgroups for each slice, and in the Linux emulation with the default that combines them.

## Open work

A second timing of the 64 threadgroups. A shorter choice of the experts was timed and gained nothing clear.
