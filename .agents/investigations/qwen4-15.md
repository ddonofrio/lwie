# QWEN4-15 · How concentrated is expert routing

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, routes of the scalar reference, offline replay · **Opened.** 2026-12-24

## Reason

[Issue #49](https://github.com/ddonofrio/lwie/issues/49), part of [#41](https://github.com/ddonofrio/lwie/issues/41). Splash keeps 6,614 of 10,240 experts in memory on this Mac. Whether LWIE should choose them in another way, and what one more GiB of them buys, depends on routes that nobody has looked at. The answer feeds the memory budget of [#53](https://github.com/ddonofrio/lwie/issues/53) and the store of [#54](https://github.com/ddonofrio/lwie/issues/54). [SPLASH-05](splash-05.md) asked for the same replay as its first step.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash recorded 98.3% of decode uses resident over 898 cycles on 2026-12-22, in an uncontrolled run |
| Mechanism | If a few experts take most uses for a long time, counting uses keeps them better than recency does. If the used set changes with the text, recency is enough. If uses are spread evenly, only more slots help |
| Prediction | Adaptive replacement at 6,614 slots gives a resident share near Splash's record. The size of the gap to the optimum is unknown |
| Control | Splash's recycler at `4250b866`, reproduced exactly on synthetic routes |
| Inputs | Two coding and two prose sessions of 8,000 generated tokens or more, still to record |
| Invariants | The replay changes no output. It reads recorded routes |
| Falsifier | A policy that misses less than Splash's in every quarter of every counted session refutes "Splash's policy is already at the optimum" |
| Measurement | Misses and waiting blocks per token, for 6,614, 7,244 and 7,874 slots and passes of 1, 2, 4 and 8 tokens. Settings chosen on one pair of sessions and counted on the other |
| Decision | Open until the real routes exist |

A replay gives reads, and their cost in time comes from [#44](https://github.com/ddonofrio/lwie/issues/44).

## Evidence

- [Routing note](../../modules/apple-m5-pro/qwen4/routing.md): the report, the assumptions and the routes to record
- Code: [concentration and prediction](../../modules/apple-m5-pro/qwen4/compute/src/routing/mod.rs), [the store](../../modules/apple-m5-pro/qwen4/compute/src/routing/store.rs) and [the report](../../modules/apple-m5-pro/qwen4/compute/examples/routing.rs)
- [Tests](../../modules/apple-m5-pro/qwen4/compute/tests/routing.rs) on synthetic routes
- **Missing.** Every result for the real model. It needs the long sessions from Splash and their routes from the reference of [#48](https://github.com/ddonofrio/lwie/issues/48).

## History

- 2026-12-24 · Opened with the replay and its tests. Adaptive replacement misses exactly as often as Splash's own recycler in each quarter of three synthetic sessions, at three store sizes and two pass widths. The optimum equals an exhaustive search in 400 small cases.

## Next step

Record the routes that the [note](../../modules/apple-m5-pro/qwen4/routing.md#routes-to-record) lists, compare the adaptive policy with Splash's counters, and fill in the tables.
