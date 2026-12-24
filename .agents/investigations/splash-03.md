# SPLASH-03 · Store keys and values in 8 bits

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen3.5 on Apple M5 Pro, 100K context · **Opened.** 2026-12-23

## Reason

Raised by the Splash study [SPLASH-01](splash-01.md) for issue [#21](https://github.com/ddonofrio/lwie/issues/21).

## Explanation

The cache reader moves 238 to 249 GB/s, so halving the bytes bounds the gain at about 15% of a plain step at 100K and 2% at 10K. The cache rounds stored values and enters only for cases whose token IDs and delivered bytes stay equal. The full experiment record is in the [study note](../../modules/splash/kv-cache.md).

## Evidence

- Record and plan: [Splash study, kv-cache.md](../../modules/splash/kv-cache.md)
- Issue [#29](https://github.com/ddonofrio/lwie/issues/29)
- [Shares of a plain step on the M5 Pro](../../modules/splash/baseline.md#results-on-the-m5-pro). Raw logs: `.build/stage-profile-evidence` in the maintainer's checkout.
- **Missing.** The rate of an int8 score kernel, the share in passes that draft, and any output comparison.

## History

- 2026-12-23 · Opened from the Splash study with the record written before implementation.
- 2026-12-23 · Protocol prepared for issue #29. No device run yet.
- 2026-12-23 · The maintainer asked that a technique is discarded only where it cannot gain, and only after looking for a better approach. The protocol now measures 10K, 50K and 100K, and a closure covers only the measured range.
- 2026-12-24 · Measured at 9ebc85d. Reading the cache takes 1.38 ms of a 31.08 ms plain step at 10K (4.4%), 6.59 of 36.38 at 50K (18.1%) and 13.14 of 42.93 at 100K (30.6%). The rest of the step does not change with the context. The share passes the 10% of the rule from about 25,000 tokens, by interpolation, so the question opens for longer contexts. Issue #29 ends here.

## Next step

Time a synthetic int8 score and value kernel against the FP16 ones over the rows of 50K and 100K positions. If it reads no faster, the question closes. Measure the attention share of passes that draft in the same session, because the served path reads the cache once for several positions and gains less. Output equality comes next and is the larger risk: int8 prompt operands changed tokens in [SPLASH-02](splash-02.md). A cache that gains only in long contexts is enabled only there.
