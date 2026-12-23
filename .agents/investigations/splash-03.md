# SPLASH-03 · Store keys and values in 8 bits

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen3.5 on Apple M5 Pro, 100K context · **Opened.** 2026-12-23

## Reason

Raised by the Splash study [SPLASH-01](splash-01.md) for issue [#21](https://github.com/ddonofrio/lwie/issues/21).

## Explanation

The cache reader moves about 245 GB/s by estimate, so halving the bytes bounds the gain at about 15% of a plain token at 110K and 2% at 10K. The cache rounds stored values and enters only for cases whose token IDs and delivered bytes stay equal. The full experiment record is in the [study note](../../modules/splash/kv-cache.md).

## Evidence

- Record and plan: [Splash study, kv-cache.md](../../modules/splash/kv-cache.md)
- Issue [#29](https://github.com/ddonofrio/lwie/issues/29)
- **Missing.** Every device measurement. All figures are estimates from code reading and the v0.0.1 report.

## History

- 2026-12-23 · Opened from the Splash study with the record written before implementation.
- 2026-12-23 · Protocol prepared for issue #29. No device run yet.

## Next step

Postponed. Take the attention stage share at 100K with the [prepared protocol](../../modules/splash/baseline.md#commands), on `main` after issues #23, #27, #28 and #30. The question closes as Rejected if attention stages are under 10% of a token. Reopen for memory when several long sequences must share 24 GiB.
