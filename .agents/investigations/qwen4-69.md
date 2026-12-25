# QWEN4-69 · What does the model lose if a block leaves out its weakest routed experts?

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, scalar reference with int8 keys and values, against Splash 1.9.1 · **Opened.** 2026-12-25

## Reason

[Issue #165](https://github.com/ddonofrio/lwie/issues/165). The expert products take about what their bytes need, so only fewer experts shorten them. The result is a decision for the maintainer, and the engine does not change here.

## Explanation

| Field | Record |
| --- | --- |
| Observation | A block weighs its eight experts by the softmax of their scores. How small the weakest weights are on real text is unknown |
| Mechanism | An expert's output is multiplied by its weight. If the weight is small, the row hardly changes without it |
| Prediction | One expert in eight costs under 0.3 points of both figures, and two cost more. A rule by weight costs less than a fixed count that leaves out as many experts, because it takes them from the rows where they weigh least |
| Limit of the gain | Issue #165 computes 0.24 ms of a plain step and about 0.6 ms of a tree of four rows for each expert left out in every block. Neither is measured |
| Control | The reference with all eight experts |
| Inputs | Weights: the four recorded sessions of [QWEN4-15](qwen4-15.md). Fidelity: the 4,096 positions of the [protocol](../../benchmarks/qwen4-fidelity.md) |
| Invariants | The best expert always runs. The prediction block keeps all eight |
| Falsifier | Every rule that leaves out one expert in eight loses more than 0.3 points of the first choices or of the odds against `run-4` |
| Measurement | First choices, odds and the surprise of the next token, for code and prose apart, each with the standard error of its difference from the control |
| Decision | Open |

The issue's first stop rule closes this if no rule leaves out one expert in eight. *A fixed count of seven always does*, so that rule cannot stop anything. The count chooses the rules to run instead: at the same number of experts left out, the ones that give away the least weight.

A difference of 0.3 points is 12 of 4,096 positions, near what chance gives. The surprise uses the whole vocabulary and shows smaller changes.

**Splash.** The kernel that chooses the experts weighs the best `top_k` by the softmax of their scores and has no limit on a weight (`runtime/metal/kernels/shared/moe.metal:18-26` at `4250b866`). A search of its code and documents for an option that leaves experts out found none.

## Evidence

- [The count](../../benchmarks/results/qwen4-weak-experts/count.py) and [the arms](../../benchmarks/results/qwen4-weak-experts/run.py)
- `--leave-out` in the [reference example](../../modules/apple-m5-pro/qwen4/compute/examples/reference.rs), with a [test](../../modules/apple-m5-pro/qwen4/compute/tests/reference.rs)
- **Missing.** Both results. The recorded weights and the model are on the measuring machine only.

## History

- 2026-12-25 · Opened with both programs and the option of the reference, before any count.

## Next step

The count, then the control and the chosen rules, on the measuring machine.
