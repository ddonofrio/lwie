# Report the expert routes of Qwen4

The routes of four long replies exist, so [issue #49](https://github.com/ddonofrio/lwie/issues/49) has its answer. [The routing note](../../modules/apple-m5-pro/qwen4/routing.md#results) holds the tables and [QWEN4-15](../investigations/qwen4-15.md) the decision. The tool itself came with [the earlier change](2026-12-24-qwen4-routing.md).

## Decisions

- The rule fixed before the data stands: a policy beats Splash's only if it reads less in every quarter of every counted session. None did.
- [The replay](../../modules/apple-m5-pro/qwen4/compute/src/routing/store.rs) gained a policy that switches between least recently used and a count of uses. Least recently used gains when the text changes, and counts of uses gain along a coding session. The report says that this policy was designed after the first results.
- Read-ahead can now ask for a lead of the guess's score. Splash's counters show one right guess in 8 to 19, and a threshold is the cheapest way to avoid the wrong ones.
- Counting the experts that the next router almost chose was tried and left out, because it raised the reads in every case.

## Validation and open work

A new test follows the switching policy through two short sequences worked out by hand, and it joins the comparison with the optimum and the store that holds every expert. The read-ahead test covers the lead. The eleven tests pass on Linux.

Splash's own counters agree with the replay on the resident share within 0.3 points. Splash's guesses are right 5% to 12% of the time, and the replay's 4.6% and 7.7%.

Nothing here measures time. The cost of a wrong guess on the Mac and a new pair of sessions for the switching policy stay open.
