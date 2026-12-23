# SPLASH-05 · Keep experts and the n-gram table between RAM and SSD

**Status.** Open · **Stage.** Analysis · **Scope.** Future Qwen4 module on Apple M5 Pro · **Opened.** 2026-12-23

## Reason

Raised by the Splash study [SPLASH-01](splash-01.md) for issue [#21](https://github.com/ddonofrio/lwie/issues/21).

## Explanation

Qwen3.5-9B is dense and fits in memory. Qwen4-35B-A3B files start at 32 GB and a token uses 9 of 257 experts per layer. The full experiment record is in the [study note](../../modules/splash/qwen4.md).

## Evidence

- Record and plan: [Splash study, qwen4.md](../../modules/splash/qwen4.md)
- **Missing.** Every device measurement. All figures are estimates from code reading and the v0.0.1 report.

## History

- 2026-12-23 · Opened from the Splash study with the record written before implementation.
- 2026-12-23 · Continued by [QWEN4-01](qwen4-01.md) and [QWEN4-03](qwen4-03.md). The routed experts take 18 GB or more at 4 bits, so the 16 GB store of this record holds at most 86% of them. QWEN4-03 restates the prediction at a share of experts.

## Next step

Postponed until a Qwen4 module starts. First step: record router choices on a code workload and simulate the slot cache offline. Refuted if more than 10% of expert uses fall outside the 16 GB most frequent experts.
