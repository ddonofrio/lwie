# Choose and test the guesses of Qwen4's draft, and join them to the engine

[Issue #90](https://github.com/ddonofrio/lwie/issues/90) asked for the speculation loop. This change adds [the tree, the choice of rows, the acceptance and the cost line](../../modules/apple-m5-pro/qwen4/compute/src/speculation.rs). [The join with the device](../../modules/apple-m5-pro/qwen4/compute/src/speculation/device.rs) puts the engine and the draft behind the loop. [The note](../../modules/apple-m5-pro/qwen4/speculation.md) explains the rules, and [QWEN4-42](../investigations/qwen4-42.md) holds the hypothesis and the protocol.

## Decisions

- **A guess gets its place before it draws its children.** Issue #90 let the choice of rows read all the drawn candidates. A test shows that a row chosen by its own children's draws changes the odds of the text.
- **Random choices go through one interface**, so the tests run the engine's own code over every draw.
- **Random numbers are never reused.** Numbers tied to a position would link the draws of two branches, and one branch can decide the rows of the other.
- **The host computes the draft's odds from its table of scores.** The chances read the odds before the cut and the draws read them after it, and the device gives only one of the two.
- **A request with a seed does not learn from the clock.** Otherwise its rows, and then its text, would change between runs.
- **The device is behind a trait** with the calls of a cycle in their order. The verify pass and the draft can then change without the loop, and the tests run whole replies without a device.
- **The device test gives the loop a known text as guesses**, some in second place, so that whole trees run and stay without a trained draft.

## Validation

`cargo test --locked` and Clippy 1.101 passed on Linux for the new files. The enumeration gives the target's odds within 1e-12. It failed when the draft kept a refused candidate, when the target kept its odds after a refusal and when children without a row were not tested. Clippy 1.101 rejects one line of `routing/mod.rs`, which another pull request corrects.

On 25 December 2026 the loop ran on the Mac mini, in a tree that joins every open piece of the engine. It was 33% to 50% faster than Splash in alternating runs, a provisional figure because nothing held the clock of the GPU, and its passes hold the fidelity gate. [The report](../../benchmarks/results/qwen4-speculation/README.md) has the figures.

## Later decisions

- **The first times and rate of a request come from that tree** (`Costs::MEASURED`), as whole cycles with the experts that they missed. They are shorter than those of the first run, which would make the loop check too few rows at the start.
- **The device test compares the kept rows with the scalar reference, given the engine's experts.** It compared scores with plain steps, within a fixed gap. Rounding can swap two experts that are nearly tied, and the scores after them then move by more.

## Open work

The comparison on main and with one client for both engines is issue #95. The engine test in its present form has run in the Linux emulator only.
