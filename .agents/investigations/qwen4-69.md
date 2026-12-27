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

## The count

28,672 tokens of the four sessions, each block apart ([both tables](../../benchmarks/results/qwen4-weak-experts/count.md)). **The weights are nearly even, so there are hardly any weak experts.** An even split would give 12.5% to each.

| Rank | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mean weight, code | 21.9% | 15.8% | 13.1% | 11.5% | 10.4% | 9.6% | 9.0% | 8.6% |
| Mean weight, prose | 21.0% | 15.8% | 13.3% | 11.7% | 10.6% | 9.8% | 9.2% | 8.7% |

| Rule | Left out of 8, code and prose | Weight left out | Fewer experts a block at 1, 4 and 8 rows, code | Prose |
| --- | ---: | ---: | ---: | ---: |
| Weight under 0.01 or 0.02 | 0.00, 0.00 | 0.0% | 0.0% | 0.0% |
| Weight under 0.05 | 0.05, 0.05 | 0.2% | 0.7%, 0.7%, 0.7% | 0.6%, 0.7%, 0.7% |
| Weight under 0.1 | 2.58, 2.40 | 21.6%, 20.5% | 32.2%, 30.5%, 29.6% | 30.0%, 27.6%, 26.4% |
| Best 7 | 1, 1 | 8.6%, 8.7% | 12.5%, 11.9%, 11.5% | 12.5%, 11.3%, 10.6% |
| Best 6 | 2, 2 | 17.6%, 17.9% | 25.0%, 23.7%, 23.0% | 25.0%, 22.7%, 21.4% |
| Best 5 | 3, 3 | 27.2%, 27.7% | 37.5%, 35.6%, 34.4% | 37.5%, 34.2%, 32.3% |
| 98% of the weight | 0.00, 0.00 | 0.0% | 0.0% | 0.0% |
| 95% of the weight | 0.02, 0.02 | 0.1% | 0.3%, 0.3%, 0.3% | 0.2%, 0.3%, 0.3% |
| 90% of the weight | 0.84, 0.84 | 6.8%, 6.9% | 10.5%, 10.1%, 9.8% | 10.4%, 9.6%, 9.2% |

- **No rule that takes only small weights leaves anything out.** Every rule that leaves out about one expert in eight gives away 7% to 9% of the weight of the experts.
- The most uneven blocks are 0 and 29. A limit of 0.05 leaves out 0.41 and 0.90 experts of 8 in block 0, for code and prose, and 0.56 in block 29 for code.

The arms of the second step are therefore the best 7 and 90% of the weight, each with the other weights as they are and scaled to one. If one of them stays inside the limit, the best 7 in the ten most uneven blocks (0, 2, 3, 4, 5, 7, 14, 18, 29, 30) follows. The best 6 follows only if the best 7 passes.

## Evidence

- [The count](../../benchmarks/results/qwen4-weak-experts/count.py) and [the arms](../../benchmarks/results/qwen4-weak-experts/run.py)
- `--leave-out` in the [reference example](../../modules/apple-m5-pro/qwen4/compute/examples/reference.rs), with a [test](../../modules/apple-m5-pro/qwen4/compute/tests/reference.rs)
- **Missing.** The fidelity. The recorded weights and the model are on the measuring machine only.

## History

- 2026-12-25 · Opened with both programs and the option of the reference, before any count.
- 2026-12-25 · The count ran on the measuring machine in 8 s. The eight weights are nearly even, so the rules by weight leave out nothing or give away 7% and more.

## Next step

The control and the arms above, on the measuring machine.
