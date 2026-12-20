# Reproducible benchmarks

Use [the module research method](../modules/research.md) to define a testable hypothesis and its falsifier. The external runner owns ordering, clocks, validation and reporting. An adapter measures the engine. Read the [development guide](DEVELOPMENT.md) before changing the protocol.

## What a case measures

The [standard matrix](tools/matrix.py) contains 65 configurations. The context sweep uses 10,000 to 110,000 input IDs in increments of 10,000. The parallel case uses two independent 50,000-token prompts. Scaling uses one, two, four and eight simultaneous 10,000-token requests. Draft diagnostics compare code, prose and conversation. History adds one earlier build to the 100,000-token case. Reuse shared cases once. Keep the 131,072-token per-sequence capacity, actual occupancy and prompt length distinct.

The default request emits 1,024 tokens. Its generation rate covers 1,023 intervals. Concurrent rates use a common start and end across lanes. The first visit uses a ready model. The second includes native reset. [Metric definitions](tools/metrics.py) distinguish pure prefill, input through the first token, generation and complete delivery.

## Evidence contract

Freeze the [experiment](schemas/experiment-v1.json) before launch. The [run schema](schemas/run-v1.json) records each visit and the raw per-request boundaries. Store elapsed times as integer nanoseconds and memory as bytes. Use null plus a reason for unavailable measurements. Keep raw experiments in `benchmarks/experiments/` on the measurement host.

### Follow an attempt

Each process owns two UUIDs. The [ledger](tools/ledger.py) writes each start under `evidence/<run_id>/start.json` before launch. The terminal line in `runs.jsonl` pins the manifest, visit, diagnostics and file digests. The [offline validator](tools/validate.py) replays the output and recomputes the record. The [ledger tests](tests/test_ledger.py) exercise these examples.

| Event | Preserved result |
| --- | --- |
| All lanes return their pinned IDs and bytes | `completed` and the raw observation |
| A token differs | `mismatch` and the first differing offset with expected and observed neighbors |
| A lane reaches its stop token early | `partial` and actual output counts |
| The process exits with an error or exceeds its deadline | `failed` or `timeout` and available diagnostics |
| A start survives an interruption | `interrupted` on recovery, exactly once |
| The device supports one sequence and the case requests two | `unsupported` with the predeclared limit for both visits |
| A sensor verifies a declared exclusion | A linked `decisions.jsonl` entry references the original run ID and rule. Another linked decision can reinstate it. |

The [figure specification](schemas/figures-v1.json) fixes names, units, filters, panels and the reference arm. The [synthetic generator](tools/fixture.py) creates artificial observations with identifiable revisions for offline tests.

### Compare matched rounds

The [analysis](tools/aggregate.py) checks the A/A range, both dispatch modes, warm-ups and every expected arm in each numbered round. A paired reduction requires complete, validated rounds. Each resample draws whole rounds with replacement using the frozen seed. Report the 2.5th and 97.5th percentiles of the resampled statistic. Use the paired latency ratio for speedup. Report the median of per-trial observations and pool the actual counts for draft acceptance.

The noise estimate takes the largest arm range and maximum deviation of paired savings from their median. A comparison qualifies only with a repeated direction, noise within budget and noise at most one fifth of the effect. Keep inconclusive observations in tables. The [plotter](tools/plot.py) writes separate first and reset directories, CSVs containing each point's run IDs, and a coverage file per figure. The history view orders builds by UTC revision date. The synthetic and measured paths use distinct input checks.
