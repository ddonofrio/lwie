# Reproducible benchmarks

Use [the module research method](../modules/research.md) to define a testable hypothesis and its falsifier. The external runner owns ordering, clocks, validation and reporting. An adapter measures the engine. Read the [development guide](DEVELOPMENT.md) before changing the protocol.

## What a case measures

The [standard matrix](tools/matrix.py) contains 65 configurations. The context sweep uses 10,000 to 110,000 input IDs in increments of 10,000. The parallel case uses two independent 50,000-token prompts. Scaling uses one, two, four and eight simultaneous 10,000-token requests. Draft diagnostics compare code, prose and conversation. History adds one earlier build to the 100,000-token case. Reuse shared cases once. Keep the 131,072-token per-sequence capacity, actual occupancy and prompt length distinct.

The default request emits 1,024 tokens. Its generation rate covers 1,023 intervals. Concurrent rates use a common start and end across lanes. The first visit uses a ready model. The second includes native reset. [Metric definitions](tools/metrics.py) distinguish pure prefill, input through the first token, generation and complete delivery.

## Evidence contract

Freeze the [experiment](schemas/experiment-v1.json) before launch. The [run schema](schemas/run-v1.json) records each visit and the raw per-request boundaries. Store elapsed times as integer nanoseconds and memory as bytes. Use null plus a reason for unavailable measurements. Keep raw experiments in `benchmarks/experiments/` on the measurement host.
