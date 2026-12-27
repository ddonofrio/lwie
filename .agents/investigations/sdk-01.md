# SDK-01 · Measure the latency the SDK and HTTP service add

**Status.** Inconclusive · **Stage.** Device test · **Scope.** OmniCoder-9B Q8_0, 100,000 prompt IDs, 102,400 positions · **Opened.** 2026-12-20

## Reason

Extracting the standalone Metal implementation into a module, SDK and daemon had to preserve its outputs and speed. The target was to resolve a 1 ms difference.

## Explanation

Four interfaces served the same greedy request: the standalone reference, the first extracted SDK, the final SDK and the CLI-loaded service over loopback HTTP. All 32 visits and 32,768 token IDs matched, and every candidate visit matched the 3,348 reference bytes.

The latency question stays open. The two A/A controls differed by 1,051.886 ms on first use and 2,830.901 ms after reset, far above the 1 ms target, and development work continued on the machine during both series. The medians of all interfaces lie within about 2 s of each other on a 150 s request.

## Evidence

- [Report](../../benchmarks/results/sdk-2026-12-20/README.md) with visit tables and build digests
- [Development note](../notes/2026-12-20-sdk-verification.md)
- [BOUNDARY-01](boundary-01.md) for the isolated call cost
- **Missing.** A run on an idle machine.

## History

- 2026-12-20 · Parity confirmed. Latency inconclusive at 1 ms.
- 2026-12-23 · Backfilled into the journal.
- 2026-12-25 · The maintainer withdrew the speed report, because the GPU clock depends on what ran before a process. [Withdrawal](../notes/2026-12-25-withdraw-speed-reports.md) Parity stays confirmed.

## Next step

Measure per-token delivery intervals on an idle machine, where the expected overhead is microseconds per token, instead of whole 150 s requests. Give that protocol a new ID.
