# LWIE 0.5.0-alpha benchmark data

This folder holds the second OmniCoder-9B Q8_0 study on Apple M5 Pro. It repeats the workloads of the [v0.0.1 study](../omnicoder-m5-pro-v2/README.md) on LWIE 0.5.0-alpha. [Issue #57](https://github.com/ddonofrio/lwie/issues/57) defines the request. Its speed report was [withdrawn](../README.md#speed-is-being-measured-again) on 25 December 2026.

**State.** Both rounds ran on 24 December 2026 at `c079d8c`. The control points gave v0.0.1 up to 10.7% more prompt speed than on 21 December, so the two days are not comparable.

- [Method](method.md): what was measured, what was reused and how the reused values were checked
- [Reproduction](reproduce.md): the commands for the device run and the offline rebuild
- [Maintenance](DEVELOPMENT.md): how to change and test the scripts
- [Summary](data/results/summary.json), [cell table](data/results/cells.csv), [evidence volumes](data/evidence/volumes.json) and [checksums](data/SHA256SUMS)
- [STOCK-02](../../../.agents/investigations/stock-02.md): the journal entry

## Output checks

Every output matched the stock reference in all its token IDs and bytes, except one workload. The 10K conversation with fixed-depth MTP differs from token 770 in both rounds and both visits, as in [v0.0.1](../omnicoder-m5-pro-v2/README.md#output-checks).

## Memory

Metal allocation after the first request, GB. The ordinary load allocates the same as MTP on. Each value is `stats.gpu_allocated_bytes.median` of the first visit in the [summary](data/results/summary.json).

| Workload | Capacity per lane | MTP off | MTP on |
| --- | ---: | ---: | ---: |
| One request, 10K to 110K | 131,072 | 14.54 | 15.49 |
| Two requests of 50K | 51,200 | 13.58 | 14.45 |
| Eight requests of 10K | 12,288 | 13.99 | 15.39 |
