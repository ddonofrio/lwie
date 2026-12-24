# QWEN4-24 · Where does 1 GB above Splash's memory gain the most

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B UD-IQ4_XS on Apple M5 Pro, one request · **Opened.** 2026-12-24

## Reason

[Issue #53](https://github.com/ddonofrio/lwie/issues/53), part of [#41](https://github.com/ddonofrio/lwie/issues/41). LWIE may hold up to 1 GB more than Splash when it gains something for it, and the memory has several possible uses.

## Explanation

| Field | Record |
| --- | --- |
| Observation | In [QWEN4-12](qwen4-12.md) a store 1 GB larger took 0.86 ms off a 25.8 ms cycle in one pair of runs, and an avoided miss was worth about 0.2 ms. In [QWEN4-15](qwen4-15.md) most of Splash's read-ahead is wrong |
| Mechanism | More resident experts mean fewer SSD reads that a block waits for. A wrong guess still being read shares the SSD with them |
| Competing explanation | The change of 0.86 ms is noise. Wrong guesses end before the needed reads start |
| Prediction | 1 GB saves about 1.1 ms at 8 checked rows and less at 4. The sign of the read-ahead's effect is unknown: it also brings right guesses |
| Control | Splash `4250b866` in a separate copy, the launch's store size, the same text cycle by cycle |
| Falsifier | A larger store that does not shorten the cycle in both repeats of every case |
| Decision | Splits the 1 GB for [#54](https://github.com/ddonofrio/lwie/issues/54) |

## Evidence

- [Protocol and rules](../../modules/apple-m5-pro/qwen4/memory-budget.md), its [reader](../../scripts/splash_store.py) with [tests](../../scripts/test_splash_store.py), and the [hand-back program](../../modules/apple-m5-pro/qwen4/compute/tests/store_handback.swift)
- **Missing.** Every device run

## History

- 2026-12-24 · Opened. Splash has no option for its read-ahead, so the protocol adds a threshold to a copy.

## Next step

Run the protocol on the Mac mini and rank the candidates.
