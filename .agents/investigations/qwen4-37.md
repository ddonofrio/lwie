# QWEN4-37 · Do the n-gram rows arrive before the pass that needs them, and how large a cache do they need?

**Status.** Open · **Stage.** Prototype · **Scope.** Qwen4-35B-A3B UD-IQ4_XS, n-gram stage on Apple M5 Pro · **Opened.** 2026-12-24

## Reason

[Issue #85](https://github.com/ddonofrio/lwie/issues/85) builds the n-gram stage of the design in [issue #54](https://github.com/ddonofrio/lwie/issues/54). A token needs 16 rows of a table of 11 GiB on the SSD, and the host fetches them between the draft and the verify command.

## Explanation

| Field | Record |
| --- | --- |
| Observation | The status record of the maintainer's Splash launch shows 57% of rows found in its cache of 208,683,008 bytes while generating (issue #41) |
| Mechanism | Two or three tokens choose eight rows together, so a cache by groups of eight answers the same questions with fewer look-ups. A group takes 588 bytes with its index, so that size holds 354,896 groups, those of 177,448 new tokens. A context of 131,072 tokens cannot fill it. Competing explanation for the 57%: the misses are n-grams that never occurred before, which no size avoids |
| Prediction | On the recorded texts the share found is the same from 32 MiB to 208,683,008 bytes. A fetch for 4 new tokens with every row absent takes less than 0.5 ms with 16 readers |
| Limit of the gain | Each 1,703,936 bytes that the cache gives back hold one more expert |
| Control | For reads: 8, 16 and 32 threads, the bytes of the row alone, blocks of 4,096 and 16,384 bytes, and the system's file cache |
| Inputs | Random tokens for the reads. For the cache, the four long texts recorded for [QWEN4-14](qwen4-14.md) |
| Invariants | Row numbers equal the reference's. The streams after the stage stay within 1e-5 of the reference, in single rows and in chains |
| Falsifier | A larger cache finds more rows on the recorded texts. Or a fetch takes so long that the verify command would wait for it |
| Measurement | [The example](../../modules/apple-m5-pro/qwen4/compute/examples/ngram_times/main.rs). Arms take turns in mirrored order. Median, 95th percentile and largest value |
| Decision | The fastest way to read becomes the default. A smaller cache goes to the memory plan if it finds as many rows |

## Evidence

- Code: [the store](../../modules/apple-m5-pro/qwen4/compute/src/ngram/store.rs), [the history](../../modules/apple-m5-pro/qwen4/compute/src/ngram/history.rs) and [the kernels](../../modules/apple-m5-pro/qwen4/compute/src/ngram/ngram.metal)
- [Tests](../../modules/apple-m5-pro/qwen4/compute/tests/ngram.rs) and [the check on the real model](../../modules/apple-m5-pro/qwen4/compute/examples/stage_check/checks/ngram.rs)
- [Explanation](../../modules/apple-m5-pro/qwen4/ngram.md)
- **Missing.** Every measurement on the Mac mini.

## History

- 2026-12-24 · Opened with the code and its tests. No measurement yet.

## Next step

Run the check on the real model and the three reports of the example on the Mac mini.
