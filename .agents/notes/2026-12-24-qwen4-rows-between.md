# Compile the Qwen4 kernels for sizes between the powers of two

[Issue #139](https://github.com/ddonofrio/lwie/issues/139) looks for the cause of the jumps at the third and the ninth row of a pass. [QWEN4-60](../investigations/qwen4-60.md) has the question and will have the times.

## Decisions

- **One setting reaches every piece.** `Settings::sizes` names the compiled numbers of rows of the dense products, the mixes, the n-gram products, the recurrent step and the expert route. The attention has one kernel for all sizes and stays out.
- **A size between keeps the form of the next power of two.** The comparison then changes the compiled size alone. `Sizes::BetweenAndThird` also gives a pass of 3 rows the forms for 2, which are mostly in registers. It is an arm of its own, because it changes the rounding.
- **The engine compiles again on a loaded model.** `Engine::compile` replaces the kernels, so the timing takes turns between both sets with the same weights and the same store.
- **Tiles of 16 rows only in passes of more than 8.** `Options::wide_tiles` compiles the expert kernels once more for those passes, so smaller passes keep theirs. Inside, a tile of up to 8 rows also runs as before. It needs the matrix units and the kernels that round alike.
- **Both stay off** until the Mac shows a gain in the whole pass.

## Validation and open work

The device tests run in the Linux emulator with both sets, and no device has run the new sizes. The emulator proves results, not times.
