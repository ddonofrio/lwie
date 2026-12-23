# SPLASH-07 · Give every projection a GPU-ordered layout

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen3.5 on Apple M5 Pro, decode · **Opened.** 2026-12-23

## Reason

Raised by the Splash study [SPLASH-01](splash-01.md) for issue [#21](https://github.com/ddonofrio/lwie/issues/21).

## Explanation

70% of trunk weights already use planes or tiles ([DECODE-01](decode-01.md), [VOCAB-01](vocab-01.md)). Plain decode reads about 257 GB/s of a stated 307 GB/s by estimate, and a layout leaves the byte count unchanged, so the remaining 30% can return about 6% of a token at most. The full experiment record is in the [study note](../../modules/splash/weight-layout.md).

## Evidence

- Record and plan: [Splash study, weight-layout.md](../../modules/splash/weight-layout.md)
- Issue [#29](https://github.com/ddonofrio/lwie/issues/29)
- **Missing.** Every device measurement. All figures are estimates from code reading and the v0.0.1 report.

## History

- 2026-12-23 · Opened from the Splash study with the record written before implementation.

## Next step

Postponed. Run the decode stage profile. Open the experiment for a projection family that reads below 230 GB/s. Rejected if every family is within 5% of the feed-forward rate.
