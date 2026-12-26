# Score ways to guess for Qwen4 without the Mac

The Mac mini runs one measurement at a time, and every idea about guesses had to wait for it. [Issue #121](https://github.com/ddonofrio/lwie/issues/121) asked for a replay of the speculation loop over recorded texts. This change adds [the replay](../../modules/apple-m5-pro/qwen4/compute/src/speculation/replay.rs), [its guide](../../benchmarks/qwen4-replay.md) and [the answers](../../modules/apple-m5-pro/qwen4/guessing.md). [QWEN4-52](../investigations/qwen4-52.md) holds the predictions and what became of them.

## Decisions

- **The replay draws under the condition that the text comes out.** A plain draw would leave the text in the first cycle. With the condition, the cycles are distributed as those of a request that wrote it.
- **It drives the loop's pieces and not `Generation`**, which reads the real clock. The issue had proposed an implementation of the `Engine` trait.
- **The program is an example of the compute crate**, because it calls the loop. The record, the cost tables and the report are under `benchmarks/`.
- **The draft is recorded with its scores after every candidate.** The earlier record has them only after the text's own token, and a tree also needs the others.
- **The chances of a drawn guess depend on its place** when sampling. The replay showed that the old form was wrong, and the new one saves modeled time on every text and with every table.
- **Copied guesses start from sampled shares** in sampled requests.

## Validation

The replay of texts that a small model wrote gives the cycles that wrote them, and fails when the condition is broken on purpose. Fixed shapes give the tokens per pass of `drafts.py` within 0.002. The enumeration of the loop's draws still gives the target's odds within 1e-12 with the new chances. Clippy and the tests ran on Linux.

## Open work

No time here is measured. The loop on the Mac has to confirm the tokens and rows per cycle. Replies that repeat are not recorded, so copied guesses stay off.
