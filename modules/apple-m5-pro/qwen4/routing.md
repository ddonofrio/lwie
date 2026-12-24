# Expert routing

Each token uses 8 of the 256 experts of each block. All 10,240 routed experts take 16.25 GiB, and Splash keeps 6,614 of them in memory on this Mac. This note asks how concentrated the uses are, how many experts a store of a given size has to read, and what more memory buys. It belongs to [issue #49](https://github.com/ddonofrio/lwie/issues/49) and the investigation [QWEN4-15](../../../.agents/investigations/qwen4-15.md).

**There are no results for the real model yet.** The tool is ready, and the routes need the Mac mini.

## The report

[The example](compute/examples/routing.rs) reads the folders that [the scalar reference records](compute/REFERENCE.md#records) and prints Markdown tables. From the [compute library](compute/README.md) run

```sh
cargo run --release --locked --example routing -- CODING PROSE --prompts 1033,812 --earlier 1
```

Each line of a folder's `sequences.txt` is one session. `--prompts` gives the prompt tokens of each session. The head of the example lists the other options. On synthetic routes, two sessions of 8,000 tokens take 17 seconds on four cores.

| Section | What it answers |
| --- | --- |
| Experts that cover the generated uses | How many experts of each block hold 90%, 99% and 99.9% of its uses |
| How much the set moves | How well the most used experts of one session, or of its first quarter, serve the others |
| What predicts the experts of a token | How many of its experts the next block's router names from this block's input, and how many the tokens before used |
| Different experts of a block in one pass | What a pass of 2, 4, 8 or 16 rows costs in experts, on accepted and on rejected rows |
| Experts read | Misses per token for each policy, store size and pass width |
| Reading ahead for the next block | Misses that reading 1, 2, 4 or 8 predicted experts ahead avoids, and the wrong reads it costs |

## Input

| File | Shape | Needed for |
| --- | --- | --- |
| `sequences.txt` | One line of token IDs for each session | Everything |
| `experts.u16` | tokens × 40 × 8, best first | Everything |
| `next-experts.u16`, `next-scores.f32` | tokens × 39 × 16, best first, the raw scores of the router of block b + 1 on the input of block b's experts | Prediction and read-ahead |

The tool checks the size of each file, and that no row repeats an expert.

`--branches` takes a folder of the same kind whose sequences follow a session for a while and then continue with tokens that a draft proposed and the model rejected. The tool finds where each one leaves its session.

## What the replay assumes

- A pass goes through the 40 blocks in order. All the experts that its rows use in a block must be in slots together.
- The prompt is read in passes of 2,048 tokens, as Splash does, and the reply in passes of `--rows` tokens. Every proposed token counts as accepted, so real passes, which also carry rejected rows, read more.
- The store keeps its content between sessions. The `--earlier` sessions fill it and are not counted.
- A miss is one expert read of 1,703,936 bytes. A block waits once however many experts it misses, so the report counts the waiting blocks too.
- Read-ahead is an upper bound: it counts every right guess as if it arrived in time, and a wrong one takes no slot and evicts nothing.
- One store serves all 10,240 experts. Splash has one recycler for each expert size, and every routed expert of this file has the same size.
- Splash visits the experts of a block in the order of its tiles, and the replay in the order of their numbers. This can change which of two equally old experts leaves.

## Policies

| Policy | Rule |
| --- | --- |
| Optimum | Evicts the expert whose next use is furthest away. If that use is not counted, or never comes, the expert goes first, because reading it again costs nothing here. It knows the future, and no policy has fewer counted misses in total |
| Adaptive, as Splash | [Splash's recycler](https://github.com/incoai/splash/blob/4250b8664936b2cfb21d556bea517c9dfe1961a8/runtime/model/SlotRecycler.hpp), adaptive replacement with protection from long prompts |
| Least recently used | Evicts the expert used longest ago |
| Frequency | Evicts the expert with the fewest uses, where a use loses half its value every so many tokens. It remembers experts that are not in memory. A lasting preference for some experts would favor it |
| Fixed | The experts most used in the earlier sessions stay for good |

The optimum is a limit for counted misses only. Another policy may have fewer waiting blocks, and the reads of prompts are free to the optimum. The column of other reads shows a policy that saves misses in the reply by reading more in the prompt.

## How to read the result

All policies replay the same routes, so the comparison is paired. A policy beats Splash's when it has fewer misses in every quarter of every counted session, which its column counts. A half-life is chosen on one pair of sessions and confirmed on the other. The value of 1 GiB is the difference between 6,614 and 7,244 slots under the same policy.

Splash's own counters check the replay. `/status` gives the experts routed and read for each measured request. The adaptive policy at 6,614 slots should land near them, a little below for lack of rejected rows.

## Routes to record

1. **Sessions.** Two coding sessions and two prose ones, one request each, at least 8,000 generated tokens, under the settings of series G in [issue #42](https://github.com/ddonofrio/lwie/issues/42). Keep the prompt, the reasoning, the answer and the token counts, and `/status` before and after. One session of each kind fills the store and chooses the settings, and the other is counted. The minimum is one of each, with the texts of [issue #43](https://github.com/ddonofrio/lwie/issues/43) as the earlier sessions.
2. **Routes.** The scalar reference over the token IDs of each session, with the three files above.
3. **Rejected rows.** Sequences that continue a session with proposals that the model rejected. [Issue #50](https://github.com/ddonofrio/lwie/issues/50) produces such proposals. About 100 places in each kind of text are enough to compare accepted and rejected rows.
