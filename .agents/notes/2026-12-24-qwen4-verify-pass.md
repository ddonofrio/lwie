# Check a tree of guesses in one pass of Qwen4

[Issue #88](https://github.com/ddonofrio/lwie/issues/88) asked for passes of 1 to 16 rows and for the commit of the rows that stay. [The guide](../../modules/apple-m5-pro/qwen4/verify-pass.md) describes the result.

## Decisions

- **The plain step is a pass of one row.** Both run the same chain, so what proves one serves the other. A plain step commits its row inside its own command.
- **One table of rows.** `Tree` holds the tokens, the parents, the positions and the n-gram windows. The tape, the attention and the n-gram history take their own form from it.
- **The captured rows of a token stay together**, as the draft reads them. The mix writes with a wider stride, and the products after it read with the same one. No kernel changed.
- **The commit goes into the caller's command.** The draft can share it, and a pass is refused until the one before has said what stays.
- **The pass starts early instead of being encoded ahead.** This differs from the design, and [QWEN4-40](../investigations/qwen4-40.md) gives the reason and times it.

## Validation and open work

The tests of the rows run on every machine. The code type-checks for Apple silicon, and no device has run it. A kept row has the bits of a plain step only where the same kernels computed both, because passes of other sizes round in other places. The tests therefore ask for equal bits from passes of one row and from passes that keep nothing, and for the limit of the kernels elsewhere. With `Settings::registers` they ask for equal bits from every chain and tree. Whether the compiler keeps that promise across the kernels of each size is not known until a device runs them.
