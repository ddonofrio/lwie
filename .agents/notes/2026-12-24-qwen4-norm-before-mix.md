# Let a dispatch norm the streams of Qwen4 before a mix

The second runs of [QWEN4-32](../investigations/qwen4-32.md) decide how the mixes of a pass are cut ([issue #80](https://github.com/ddonofrio/lwie/issues/80)) and explain half of the extra time that they showed in a pass ([issue #130](https://github.com/ddonofrio/lwie/issues/130)).

## Decisions

- **Splash's cut is in the module, off by default.** A small dispatch adds the output of the last block and leaves normed streams, and two products follow. In the chain of the dense parts it saves 0.11 to 0.19 ms of the 7.3 at one row, 0.04 to 0.08 at 8 rows and 0.2 to 0.3 at 16. Behind the expert step it was level. It becomes the default where the whole pass confirms the gain.
- **`encode_down` encodes that dispatch and its barrier itself.** It takes the output of the last block as an option, so every caller has to say who adds it. With `None` and `encode_add` a caller stays right in every pass.
- **The first half gives its streams more groups.** Where the second half sums the streams, a group can take one or two of them. The 80 mixes take 0.2 ms less at 3 to 6 rows and 0.1 less at 8 and 16. At one row the scales computed once lead now too, so they are the default everywhere.
- **A mix in one dispatch is out.** Its groups waited for each other by polling. It lost 0.17 to 0.44 ms over the 80 mixes at one to 8 rows, so the kernel left the code. [Commit e25d766](https://github.com/ddonofrio/lwie/tree/e25d76619992834c95cddf9f9b8f6c5a9506960a/modules/apple-m5-pro/qwen4/compute/src) keeps it.
- **The mode `place` stays** in the timing program. It showed that a command for each half, as the engine times its parts, adds 0.3 ms to the mixes.

## Validation

The times come from the Mac mini, with the norm dispatch still in the timing program. The kernel moved into the module without a change of its arithmetic. There it passes its tests and `mixes-before` on the real model on the Mac mini. So do the split streams in the sizes of 4 and 8 rows. Those of one, two and 16 rows have only passed in the emulator.

## Open work

The check `mixes` with the sizes of one, two and 16 rows, and the times of the whole pass.
