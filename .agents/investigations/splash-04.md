# SPLASH-04 · Serve multi-token prediction in the standard build

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen3.5 plugin on Apple M5 Pro, greedy and sampled · **Opened.** 2026-12-23

## Reason

Raised by the Splash study [SPLASH-01](splash-01.md) for issue [#21](https://github.com/ddonofrio/lwie/issues/21).

## Explanation

The benchmark build measures 2.8× generation at 10K with the model's own head at fixed depth ([MTP-01](mtp-01.md)). The adaptive loop of [MTP-02](mtp-02.md) is absent from the plugin. A verification pass returns the tokens plain steps return, also under seeded sampling, so serving it preserves outputs. The full experiment record is in the [study note](../../modules/splash/speculation.md).

## Evidence

- Record and plan: [Splash study, speculation.md](../../modules/splash/speculation.md)
- Issue [#27](https://github.com/ddonofrio/lwie/issues/27)
- **Missing.** Every device measurement. All figures are estimates from code reading and the v0.0.1 report.

## History

- 2026-12-23 · Opened from the Splash study with the record written before implementation.

## Next step

Implement the plan in the note. Refuted by served sampled generation under 1.5× plain at 10K or by any token difference.
