# MTP-01 · Compare fixed four-token MTP with stock draft-mtp

**Status.** Inconclusive · **Stage.** Device test · **Scope.** `bench-mtp` build, OmniCoder-9B Q8_0 with the Qwen3.5-9B prediction head · **Opened.** 2026-12-21

## Reason

llama.cpp ships multi-token prediction for this model family. The [stock comparison](stock-01.md) needed both engines to draft the same way.

## Explanation

The head adds 15 tensors and 258,557,952 bytes. Each step submits four drafts, or the remaining output budget, and the target verifies them greedily. Both engines ran with lookup disabled. A short fixture proposed 29 drafts and accepted eight in each engine, with all 16 IDs matching ordinary greedy output.

The report's figure 10 gives acceptance per workload. The headline results of STOCK-01 use MTP on in both engines. The gain of MTP over plain decoding inside LWIE is not stated as a qualified comparison, and the path stays limited to the benchmark build. Whether to ship it in the service is undecided.

## Evidence

- [Protocol and identity](../../benchmarks/omnicoder-mtp.md), [report, MTP acceptance](../../benchmarks/results/omnicoder-m5-pro-v2/report.md#mtp-acceptance)
- Code: [fixed_mtp.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/fixed_mtp.rs), [mtp.rs](../../modules/apple-m5-pro/qwen3.5/compute/src/mtp.rs)
- Development notes: [identity](../notes/2026-12-21-omnicoder-mtp-identity.md), [measurement](../notes/2026-12-21-head-measurement.md), [draft tail](../notes/2026-12-21-draft-tail.md)
- **Missing.** A paired MTP-on against MTP-off comparison in LWIE with the precision check, and a decision for the service.

## History

- 2026-12-21 · Measured within the v0.0.1 study.
- 2026-12-23 · Backfilled into the journal.

## Next step

Extract the MTP-on against MTP-off cells for LWIE from the published summary. Issue #21 asks whether to finish this path or use a separate draft model. Record that under [SPLASH-01](splash-01.md).
