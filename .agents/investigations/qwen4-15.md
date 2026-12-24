# QWEN4-15 · How concentrated is expert routing

**Status.** Confirmed · **Stage.** Analysis · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, routes of the scalar reference, offline replay · **Opened.** 2026-12-24

## Reason

[Issue #49](https://github.com/ddonofrio/lwie/issues/49), part of [#41](https://github.com/ddonofrio/lwie/issues/41). Splash keeps 6,614 of 10,240 experts in memory on this Mac. Whether LWIE should choose them in another way, and what one more GiB of them buys, depends on routes that nobody has looked at. The answer feeds the memory budget of [#53](https://github.com/ddonofrio/lwie/issues/53) and the store of [#54](https://github.com/ddonofrio/lwie/issues/54). [SPLASH-05](splash-05.md) asked for the same replay as its first step.

## Explanation

| Field | Record |
| --- | --- |
| Observation | Splash recorded 98.3% of decode uses resident over 898 cycles on 2026-12-22, in an uncontrolled run |
| Mechanism | If a few experts take most uses for a long time, counting uses keeps them better than recency does. If the used set changes with the text, recency is enough. If uses are spread evenly, only more slots help |
| Prediction | Adaptive replacement at 6,614 slots gives a resident share near Splash's record. The size of the gap to the optimum is unknown |
| Control | Splash's recycler at `4250b866`, reproduced exactly on synthetic routes |
| Inputs | Two coding sessions and one prose session of 8,192 generated tokens, and one prose session of 4,096, because it repeats a pattern from its middle on |
| Invariants | The replay changes no output. It reads recorded routes |
| Falsifier | A policy that misses less than Splash's in every quarter of every counted session refutes "Splash's policy is already at the optimum" |
| Measurement | Misses and waiting blocks per token, for 6,614, 7,244 and 7,874 slots and passes of 1, 2, 4 and 8 tokens. Settings chosen on one pair of sessions and counted on the other |
| Decision | Confirmed: the adaptive policy keeps 98.2% to 99.6% of the uses resident in the four sessions, and Splash's counters say 98.3% to 99.6%. No policy met the falsifier. The optimum still reads about a third as many experts as Splash's policy, so that policy is not at the optimum, and the best alternative reads 6% to 11% less without winning every quarter. That rule settles only whether a policy beats Splash's. The switching policy stays a candidate for #54, to be settled on new sessions and in time |

A replay gives reads, and their cost in time comes from [#44](https://github.com/ddonofrio/lwie/issues/44).

## Evidence

- [Routing note](../../modules/apple-m5-pro/qwen4/routing.md): the report, the assumptions and the routes to record
- [Results](../../modules/apple-m5-pro/qwen4/routing.md#results): every table, the comparison with Splash's counters and the limits
- Code: [concentration and prediction](../../modules/apple-m5-pro/qwen4/compute/src/routing/mod.rs), [the store](../../modules/apple-m5-pro/qwen4/compute/src/routing/store.rs) and [the report](../../modules/apple-m5-pro/qwen4/compute/examples/routing.rs)
- [Tests](../../modules/apple-m5-pro/qwen4/compute/tests/routing.rs) on synthetic routes
- The routes come from the reference of [#48](https://github.com/ddonofrio/lwie/issues/48), and Splash's replies and counters from [#42](https://github.com/ddonofrio/lwie/issues/42). They stay outside the repository.
- **Missing.** The time that a read costs, a new pair of sessions for the switching policy, and texts with a final answer.

## History

- 2026-12-24 · Opened with the replay and its tests. Adaptive replacement misses exactly as often as Splash's own recycler in each quarter of three synthetic sessions, at three store sizes and two pass widths. The optimum equals an exhaustive search in 400 small cases.

- 2026-12-24 · Confirmed on the real routes. The median block needs 121 of 256 experts for 90% of the uses. The set follows the kind of text. One more GiB takes away 36% of the reads. Least recently used and counts of uses did not win every quarter. A policy that switches between them was added after seeing that, and it reads 11% and 6% fewer experts in the two pairs, with one quarter of eight lost in each.
- 2026-12-24 · Splash's counters show that 59% to 82% of the experts it reads while generating are wrong guesses of its read-ahead. Between 5% and 12% of its guesses are right, and 7.7% and 4.6% in the two pairs of the replay.

- 2026-12-24 · The switching policy loses in the first 256 tokens of a reply that follows another kind of text. It stays a candidate for the store. The peer review of [#76](https://github.com/ddonofrio/lwie/pull/76) asked to state that the 36% is unconfirmed for passes with rejected rows.

## Next step

[#53](https://github.com/ddonofrio/lwie/issues/53) weighs the 36% against what the memory gives elsewhere. [#54](https://github.com/ddonofrio/lwie/issues/54) chooses the policy and the read-ahead of the store. Two things need the Mac: whether wrong guesses delay the reads that a block waits for, and what the switching policy gives on new sessions.
