# QWEN4-28 · Where does 1 GB above Splash's memory gain the most

**Status.** Confirmed · **Stage.** Measured in Splash · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, Splash 1.9.1 on Apple M5 Pro, one request, temperature 0 and fixed rows · **Opened.** 2026-12-24

> **The times and speeds of this entry are provisional.** They were taken before [the rule for steady timing](../../benchmarks/steady.md), and no run has its verdict. The counts of experts stand.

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
| Decision | In Splash experts are the best measured use of the GB, and they are LWIE's default for it. Against the model's own block the choice is open at LWIE's larger store. Read-ahead of one guess per block pays on code and costs no memory. Both feed [#54](https://github.com/ddonofrio/lwie/issues/54) |

## Evidence

- [Protocol and rules](../../modules/apple-m5-pro/qwen4/memory-budget.md), its [reader](../../scripts/splash_store.py) with [tests](../../scripts/test_splash_store.py), and the [hand-back program](../../modules/apple-m5-pro/qwen4/compute/tests/store_handback.swift)
- [Results](../../modules/apple-m5-pro/qwen4/memory-budget.md#results) of 82 runs. Logs and traces stay on the Mac in `~/lwie-splash-store`
- [LWIE's cycle profile](../../modules/apple-m5-pro/qwen4/cycle-profile.md#the-cycle): with 8,866 slots 0.2 to 1.7 experts miss per cycle, and the wait for them limits the gain there to about 1% to 3% of the cycle, in short replies at short contexts
- **Missing.** Times with an accepted verdict, any comparison of store sizes in of LWIE's own loop, read-ahead with a larger store, and sampled text

## History

- 2026-12-24 · Opened. Splash has no option for its read-ahead, so the protocol adds a threshold to a copy.
- 2026-12-24 · First round, 52 runs. 1 GB more of experts shortens the cycle in both repeats of all five cases, by 1.10 ms on average against 0.48 of noise. Turning the read-ahead off makes code 0.9 to 1.7 ms slower, against the idea that wrong guesses hurt. The short prose text never fills the larger stores.
- 2026-12-24 · Second round, 30 runs, planned after seeing the first. Over long replies 1 GB saves 1.13 and 1.30 ms of 23.0 on code, and 0.58 and 0.52 of 19.2 on prose. Two or four guesses per block are slower than one. Confirmed at this scope.
- 2026-12-24 · The [peer review](https://github.com/ddonofrio/lwie/pull/105) limited the verdict to Splash's store size and kept a second guess open, if it starts after the first one is complete.
- 2026-12-26 · Renumbered from QWEN4-25, which main gave to another question. The times are marked provisional: the fan was automatic, and mirrored repeats in separate processes do not show the clock. LWIE's loop is in main, and its profile limits the gain of more slots in short replies at short contexts. Long replies and long contexts stay open. The decision stands until LWIE's own comparison.

## Next step

Repeat the comparison of store sizes in LWIE's own loop on the [steady testbed](../../benchmarks/steady.md), in long replies and long contexts ([#190](https://github.com/ddonofrio/lwie/issues/190)). Time one guess per block there with its larger store ([#107](https://github.com/ddonofrio/lwie/issues/107)), and compare 349 experts with the model's own block ([#144](https://github.com/ddonofrio/lwie/issues/144)). Reopen if LWIE's misses cost much more or less than Splash's 0.2 ms.
