# SPLASH-06 · Draft with a DFlash model

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen3.5 on Apple M5 Pro · **Opened.** 2026-12-23

## Reason

Raised by the Splash study [SPLASH-01](splash-01.md) for issue [#21](https://github.com/ddonofrio/lwie/issues/21).

## Explanation

A DFlash draft for Qwen3.5-9B exists and proposes eight tokens per cycle. It costs about 2 GB and new kernels, and it was trained against the base model while OmniCoder is a fine-tune. The full experiment record is in the [study note](../../modules/splash/speculation.md).

## Evidence

- Record and plan: [Splash study, speculation.md](../../modules/splash/speculation.md)
- **Missing.** Every device measurement. All figures are estimates from code reading and the v0.0.1 report.

## History

- 2026-12-23 · Opened from the Splash study with the record written before implementation.

## Next step

Postponed until [SPLASH-04](splash-04.md) reports accepted length per width and head draft cost. Refuted if the served head's mean accepted length at width eight is above 6, or a draft cycle costs more than 0.5 plain steps.
