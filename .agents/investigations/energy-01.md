# ENERGY-01 · Report energy per token in the benchmark

**Status.** Inconclusive · **Stage.** Analysis · **Scope.** Benchmark instruments on Apple M5 Pro · **Opened.** 2026-12-20

## Reason

The benchmark plan of issue [#8](https://github.com/ddonofrio/lwie/issues/8) included an energy figure, number 9.

## Explanation

The maintainer withdrew figure 9 after an instrument review. The available component counters covered a different measurement domain from the request being timed, so no energy claim could be tied to a visit. The ledgers keep the energy fields as unavailable with their reasons, and the report keeps the remaining figure numbers.

## Evidence

- [Study closure note](../notes/2026-12-21-omnicoder-v0-0-1-benchmarks.md)
- [Run schema and energy reconciliation](../../benchmarks/README.md)
- **Missing.** The instrument review itself and the name of the counters examined.

## History

- 2026-12-21 · Figure withdrawn.
- 2026-12-23 · Backfilled into the journal.

## Next step

Reopen when an instrument can attribute energy to one process over one request interval on the M5 Pro. Run an A/A check of that instrument first.
