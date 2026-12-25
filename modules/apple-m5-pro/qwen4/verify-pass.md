# The verify pass

> **Speeds on this page are provisional.** [Why](../../../benchmarks/results/README.md#speed-is-being-measured-again)

[Back to the module](README.md) · Investigation [QWEN4-40](../../../.agents/investigations/qwen4-40.md) · [The plain step](plain-step.md)

A verify pass reads up to 16 tokens at once and gives the best ones to follow each. The first one is the last known token of the text and the others are guesses. On the M5 Pro a tree of 8 rows takes 22.3 ms and one row 12.7. [The results](../../../benchmarks/results/qwen4-verify-pass/README.md) have every size.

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
2. `Engine::keep` takes the rows that stay, a path from the text on, or none. It writes into a command of the caller, which can hold the draft too. The caller has to commit it before the next pass. Nothing checks that, so the call is `unsafe`.

`Engine::encode_ahead` and `Engine::verify_ahead` are the same pass in two parts, for a caller that wants its commands [on the device before their turn](speculation.md#commands-before-their-turn). The first encodes a pass of a fixed size, and the second gives it the rows. The rows that are missing repeat the first one. `Engine::verify` stays as it is and is the way of every pass that its gate has lost.

A plain step is a pass of one row that keeps itself. If an expert comes too late, the pass runs again with the host between the blocks, as [the plain step](plain-step.md#commands) does. The first run can already have written the recurrent state with the rows that waited. The tape forgets those rows when it plans the write, so the second run reads the new state and does not apply them again. Everything else that the first run wrote is in places that the second one writes over.

## Rounding

Passes of different sizes use different kernels, and some round their rows to BF16. So a kept row differs from a plain step within the limit of those kernels. It has the same bits when the same kernels ran, and a refused row changes nothing. `Settings::registers` leaves out the matrix units and gives every size the same compiled kernels and every expert tile the same form in them, because fast math can order the same sums in another way in each. So the rows beside a path do not change a bit of it. Other groups of the same tokens do: the recurrent step takes the rows before an output into its products, in an order that follows their places. So plain steps and a chain differ in the last bits also there, and a BF16 rounding after them can make that 1e-3 of a row. Checks for equal results load the engine that way. It is slower and never the default.

## Measurements

Passes of 1, 2, 4, 8 and 16 rows and trees all reach the fidelity marks. Their first choices differ from those of one-row passes in about 3% of the positions, so a reply can depend on the sizes of its passes. [The timing program](compute/DEVELOPMENT.md#time-the-verify-pass) gives the cost by rows and compares the forms of a pass. [The fidelity protocol](../../../benchmarks/qwen4-fidelity.md) reads the reference texts in chains of every compiled size, and once in trees, where refused rows stand beside the text. The same program replays the passes of a recorded generation.
