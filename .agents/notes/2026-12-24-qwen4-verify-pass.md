# Check a tree of guesses in one pass of Qwen4

[Issue #88](https://github.com/ddonofrio/lwie/issues/88) asked for passes of 1 to 16 rows and for the commit of the rows that stay. [The guide](../../modules/apple-m5-pro/qwen4/verify-pass.md) describes the result.

## Decisions

- **The plain step is a pass of one row.** Both run the same chain, so what proves one serves the other. A plain step commits its row inside its own command.
- **One table of rows.** `Tree` holds the tokens, the parents, the positions and the n-gram windows. The tape, the attention and the n-gram history take their own form from it.
- **The captured rows of a token stay together**, as the draft reads them. The mix writes with a wider stride, and the products after it read with the same one. No kernel changed.
- **The commit goes into the caller's command.** The draft can share it, and a pass is refused until the one before has said what stays.
- **In registers, every tile of experts takes the form for 8 rows.** The device test showed that the form of a tile changes the last bits under fast math.
- **The pass starts early instead of being encoded ahead.** This differs from the design, and [QWEN4-40](../investigations/qwen4-40.md) gives the reason and times it.

## Validation and open work

The tests of the rows run on every machine. The device tests pass on the M5 Pro. They compare chains of 1 to 16 rows and trees with the scalar reference. A token counts up to the block where two experts with almost the same score swap, and the rest stays within 3e-2, because passes of several rows round their rows to BF16. Noise of that size on every product of the reference gives 1.2e-2 to 1.9e-2. Equal bits are asked from passes of one row, from passes that keep nothing or are lost, and with `Settings::registers` from a path with and without other branches after it.
