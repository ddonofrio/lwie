# BOUNDARY-01 · Price one call through the V1 module boundary

**Status.** Confirmed · **Stage.** Prototype · **Scope.** Synthetic module linked into the executable, host CPU of Apple M5 Pro · **Opened.** 2026-12-20

## Reason

The module interface carries a JSON command, a borrowed token slice and one callback per token. The project needed its cost separated from inference before accepting the design.

## Explanation

The example sends 100,000 synthetic input IDs through a direct function and through the V1 entry, with 1,024 callbacks per request. After warm-up, 32 blocks of 500 requests alternate ABBA and BAAB.

Median overhead was 2.257 µs per request, range 1.101 to 3.982 µs. That is about 2 ns per token against a decode step of roughly 11 to 30 ms, so the boundary is not worth optimizing. No prediction written before the run was found. The status rests on the measurement resolving the effect at its own scale. Dynamic library selection, real inference and client transport are outside this scope.

## Evidence

- [Procedure](../../module-api/README.md#measure-the-call-boundary) and [example](../../module-api/examples/boundary.rs)
- [Results](../../benchmarks/results/sdk-2026-12-20/boundary.csv), summarized in the [SDK report](../../benchmarks/results/sdk-2026-12-20.md#isolated-call)
- [Development note](../notes/2026-12-20-boundary-cost.md)

## History

- 2026-12-20 · Measured.
- 2026-12-23 · Backfilled into the journal.

## Next step

Reopen if the interface gains per-token work, such as a second callback or a serialized record per token.
