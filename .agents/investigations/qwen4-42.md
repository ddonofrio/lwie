# QWEN4-42 · Does the speculation loop generate faster than Splash with the text the target would give?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, one sequence, sampled and greedy · **Opened.** 2026-12-24

## Reason

[Issue #90](https://github.com/ddonofrio/lwie/issues/90) joins the draft and the verify pass, from the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). It gives the first generation rate to set beside Splash's.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash's cycle takes 18.10 + 0.86·R ms for R rows and gives 2.08 to 2.76 tokens (PR #72 and PR #74). The best tree of 16 rows gives 3.00 tokens per pass with incoai's draft when sampling (PR #75) |
| Mechanism | A row is checked when its chance of a token is worth its time. Every child drawn is tested, so the choice of rows changes the speed and not the odds of the text. Competing explanation for a slow result: the chances or the line are wrong, and rows are bought that do not pay |
| Prediction | The emitted tokens follow the target's odds exactly for every choice of rows that the loop makes. At temperature 0 the tokens equal those of plain steps, except where two scores are within rounding. The rate passes Splash's 101.7 to 113.1 tokens/s on the four prompts of issue #42 |
| Limit of the gain | Tokens per pass cannot exceed one more than the levels of the draft, eight |
| Control | Splash in alternating runs, and plain steps with the same expert store |
| Inputs | The four prompts of issue #42, 1,024 tokens, launch sampling and temperature 0 |
| Invariants | A row never depends on the draws of its own children. No random number serves two choices. A seed repeats a reply |
| Falsifier | An enumeration where a text's odds differ from the target's, or a rate below Splash's |
| Measurement | Tokens per second, time, tokens and rows per cycle, missing experts and time without GPU work, then the five ABBA comparisons of issue #90 |
| Decision | Each shape, cut and store size takes the arm that wins. The loop is on by default if it beats plain steps |

## Evidence

- Code: [the host's part](../../modules/apple-m5-pro/qwen4/compute/src/speculation.rs)
- Tests: [every draw of small models](../../modules/apple-m5-pro/qwen4/compute/tests/speculation.rs)
- Device: [the join with the engine and the draft](../../modules/apple-m5-pro/qwen4/compute/src/speculation/device.rs), [its test](../../modules/apple-m5-pro/qwen4/compute/tests/speculation_device.rs) and [the program that measures](../../modules/apple-m5-pro/qwen4/compute/examples/speculate/main.rs)
- [The note on the loop](../../modules/apple-m5-pro/qwen4/speculation.md)
- **Missing.** Every run on a device.

## History

- 2026-12-24 · Opened with the tree, the choice of rows, the acceptance and their tests. The enumeration confirms the odds of the text on small models. It also shows that the rule in issue #90 is too wide: a row chosen by the draws of its own children changes the text by more than 1e-3.
- 2026-12-24 · Added the cycle that joins the draft and the pass, tested with small models in place of the device.
- 2026-12-24 · Joined the cycle to the verify pass and the draft. It is type-checked for Apple silicon and has not run. Reading the two showed that the draft read the output head in the order of the file, after the engine had arranged it for the dense products. The draft now reads the arranged order.

## Next step

Run the device test, then the program on the Mac mini. The verify pass of issue #88 gives the cost of a row and of each size of pass, and until then the start values are Splash's. Read-ahead stays off in these figures, because it is the question of issue 107. The check of PR 105 with 587 slots fewer joins the comparisons. One more compares `repeatable` with the free choice of rows.
