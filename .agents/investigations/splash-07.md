# SPLASH-07 · Give every projection a GPU-ordered layout

**Status.** Open · **Stage.** Analysis · **Scope.** Qwen3.5 on Apple M5 Pro, decode · **Opened.** 2026-12-23

## Reason

Raised by the Splash study [SPLASH-01](splash-01.md) for issue [#21](https://github.com/ddonofrio/lwie/issues/21).

## Explanation

70% of trunk weights already use planes or tiles ([DECODE-01](decode-01.md), [VOCAB-01](vocab-01.md)). A layout leaves the byte count unchanged. The remaining 30% reads at 278 to 280 GB/s in a plain step against 296 for the fastest layout, which bounds the gain at 1.4% to 1.6% of the projections. The full experiment record is in the [study note](../../modules/splash/weight-layout.md).

## Evidence

- Record and plan: [Splash study, weight-layout.md](../../modules/splash/weight-layout.md)
- Issue [#29](https://github.com/ddonofrio/lwie/issues/29)
- [Family rates and stage times on the M5 Pro](../../modules/splash/baseline.md#results-on-the-m5-pro). Raw logs: `.build/stage-profile-evidence` in the maintainer's checkout.
- **Missing.** Rates of the same tensors with another kernel shape or layout.

## History

- 2026-12-23 · Opened from the Splash study with the record written before implementation.
- 2026-12-23 · Protocol prepared for issue #29. The decision moves from the step profile to the rate of each whole family, because command boundaries can bias stages of about 70 µs by more than the 5% margin. No device run yet.
- 2026-12-23 · The maintainer asked that a technique is discarded only where it cannot gain, and only after looking for a better approach. The rule now covers every pass width and drops the 230 GB/s threshold.
- 2026-12-24 · Measured at 9ebc85d, in two processes of 9 rounds and two of 27. The spread of 1% was exceeded at every width, so the rules give no verdict. The medians of the four runs agree within 1%. The recurrent family falls below 95% of the faster feed-forward layout in passes of 1, 2, 4 and 8 positions and the attention family in passes of 1, 2 and 4. At 16 neither does. The bound is 1.4% to 1.6% of the projections of a plain step, 2.5% to 2.9% in passes of 2 and 4, and 1.4% or less in wider ones. Issue #29 ends here.
- 2026-12-24 · Two observations weaken the layout as the cause. Both were made after the run.
  - In a plain step the smallest products pull the families down. The recurrent alpha and beta products read at 45 GB/s, and keys and values at 236. Without them both families reach 96% to 97% and the bound falls to 0.8% to 1.0%. **Estimate,** because it subtracts step profile times from family times.
  - In a pass of 4 the feed-forward down tensor, already in tiles, reads 255 to 257 GB/s. The recurrent family in GGUF order reads 260. A layout made for the GPU does not prevent the loss there, so the kernel shape is a competing explanation. With the down tensor included, the bound at 4 positions is 5.2% to 5.6%.
- 2026-12-29 · The sweep of [issue #295](https://github.com/ddonofrio/lwie/issues/295), with a rule fixed before it: a shape has to take 1% less in all four processes, with the same bits, and then shorten the whole pass in four new ones. At 2 positions three shapes pass. Down takes 2.0% to 2.4% less, the recurrent family 1.2% to 2.9% and the attention family 1.2% to 1.3%. At 4 positions none does. Together they take 0.7% to 0.8% off a whole pass of 2 rows in four new processes, 33.23 to 33.31 ms against 33.47 to 33.55. Equal arms differ by 0.07 ms at most, and passes of 4, 5 and 8 rows run the same kernels as before. The three are on. [The figures](https://github.com/ddonofrio/lwie/issues/295#issuecomment-8191291080) and [the raw output](https://github.com/ddonofrio/lwie/tree/6ab8bf8a/benchmarks/results/beta-forms/raw). The share of 2-row passes in a reply was not measured.

## Next step

None for the shapes. The layout itself stays open with the bound above. A 4-bit format with a Qwen4 module reopens it.
