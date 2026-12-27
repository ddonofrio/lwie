# Let the Qwen4 draft guess from a short list of tokens

[Issue #141](https://github.com/ddonofrio/lwie/issues/141) asked for a smaller read of the head in the draft. This change adds [the list and its rule](../../modules/apple-m5-pro/qwen4/draft.md#fewer-tokens-to-score). [QWEN4-62](../investigations/qwen4-62.md) holds the scores and the protocol.

## Decisions

- **Listed rows are copied, although the ticket wanted them read in place.** In the arranged head a token's bytes lie in pieces between those of 31 others. The copy is 6.9 MB.
- **The GPU copies them** beside the first step of the run, so the host moves only IDs.
- **The rule counts misses, not kinds of text.** The list then turns itself off where it does not fit.
- **The list belongs to one request**, or a seed would depend on earlier traffic.
- **Splash's ranges stay** as `Vocabulary::of`, for the control arm and the record that is compared with `dflash.py`.

## Validation

The host tests and Clippy 1.100 passed on Linux. The device tests of the draft passed in the emulation, also with the dispatches of a step in reverse order. On the Mac mini they pass too, at c66b1d9c. The times are in QWEN4-62. They are provisional, because they were taken before [the rule for steady timing](../../benchmarks/steady.md).

## Open work

The gain in whole replies is modeled from provisional times. About 100 pairs of replies would show it. Temperature 0 waits for records with the target's best tokens.
