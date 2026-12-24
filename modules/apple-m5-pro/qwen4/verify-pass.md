# The verify pass

[Back to the module](README.md) · Investigation [QWEN4-40](../../../.agents/investigations/qwen4-40.md) · [The plain step](plain-step.md)

A verify pass reads up to 16 tokens at once and gives the best ones to follow each. The first one is the last known token of the text and the others are guesses. **Nothing here has run on a device yet.**

## Its rows

Each token is a row, and names the row that it follows. A row sees the text and the rows on its own path, so one pass can hold several continuations. [The table of the pass](compute/src/engine/pass.rs) gives each piece its form of the tree.

| Piece | What a pass leaves until the commit | What the commit does |
| --- | --- | --- |
| [Recurrent step](recurrent-step.md) | The inputs of every row on the tape. The state holds no row of the pass | Marks the kept rows. A later pass applies them |
| [Attention](attention.md) | Keys and values after those of the text, in the order of the rows | Moves the kept ones to their positions, in one dispatch for the ten blocks |
| [N-gram rows](ngram.md) | A place for each row | Marks the kept places |
| Rows for the draft | The captured rows of row `r` at place `r` | Nothing. The draft takes the list of kept rows |

## Its calls

1. `Engine::verify` runs the rows, waits, and gives the best tokens of each. The text stays as it was.
2. `Engine::keep` takes the rows that stay, a path from the text on, or none. It writes into a command of the caller, which can hold the draft too. The caller commits it before the next pass.

A plain step is a pass of one row that keeps itself. If an expert comes too late, the pass runs again with the host between the blocks, as [the plain step](plain-step.md#commands) does.

## Rounding

Passes of different sizes use different kernels, and some round their rows to BF16. So a kept row differs from a plain step within the limit of those kernels. It has the same bits when the same kernels ran, and a refused row changes nothing. `Settings::registers` leaves the matrix units out of every kernel, so the number of rows no longer chooses the arithmetic. Checks for equal results load the engine that way. It is slower and never the default.

## Open measurements

[The timing program](compute/DEVELOPMENT.md#time-the-verify-pass) gives the cost by rows and compares the forms of a pass. [The fidelity protocol](../../../benchmarks/qwen4-fidelity.md) reads the reference texts in chains of 8 rows.
