# Developing benchmark tools

Follow the [project workflow](../DEVELOPMENT.md). Use Python 3.11 or newer and install [the pinned dependencies](requirements.txt) in a virtual environment. From the repository root run

```sh
PYTHONPATH=benchmarks python -B -m unittest discover -s benchmarks/tests
```

Preserve each published schema and its interpretation. For a changed contract, introduce a new schema version with a validator, fixture and explicit tests for the accepted version. Link a protocol change to its parent with a fresh experiment ID. Keep measured, synthetic and diagnostic results distinct.

A tool that times an engine on a Mac runs each process inside a [steady testbed](steady.md), keeps its records and drops the times of refused runs. [Its tests](tests/test_steady.py) judge recorded samples and run on every system.

Test clock ordering, reset accounting, output lengths, unsupported cases, failed attempts, energy coverage and draft reconciliation independently. Test actual overlap using shared monotonic timestamps. The generation energy metric uses gross whole-system energy over exactly the interval measured for generation. The memory denominator is peak process RSS in that same interval.

## Fixture and offline validation

Run `PYTHONPATH=benchmarks python -B -m tools.pack` to rebuild the archive after intentional changes to its [generator](tools/fixture.py). Compare its digest across two runs. Execute `python benchmarks/benchmark.py fixture` in a fresh checkout to verify the archive, both visits and all outputs. CI exercises this path independently of GPU access.

The [runner](tools/runner.py) verifies the full model, executable and library hashes and keeps the file identities fixed across launches. A single writer holds the machine lock inside the experiment store. Use the same store for every job on the device. Host snapshots bracket each process. Report wall-clock drift against the common monotonic clock in nanoseconds. RSS is a sampled peak at a nominal 50 ms interval. Each sample has an actual timestamp. Use a validated synchronized power source for gross whole-system energy.

## Add a native adapter

1. Build a standalone executable that reads one [job](tools/runner.py) as UTF-8 JSON from stdin. Read each hashed file of ordered prompt IDs. Write progress to stderr.
2. Load one set of weights. Capture effective configuration from the engine and capacity from the initialized context. Use the host's `CLOCK_MONOTONIC` nanosecond timebase for every endpoint. On Windows the SDK adapter reads `QueryPerformanceCounter` in nanoseconds and names that clock. The runner accepts only `CLOCK_MONOTONIC`. Align device clocks before exporting events. Emit exactly two JSON lines on stdout, first and reset. Capture each line after the visit's final delivery. Flush the first before starting the second.
3. Follow the [stock example](adapters/llama.cpp). Supply `visit`, `batch_start_ns`, `batch_end_ns`, `load_ns`, `reset_ns`, `clock_origin`, `mtp_enabled`, `observed`, `requests` and `outputs`. Each output holds `ids` and `bytes_hex` in lane order. Each request follows the [run schema](schemas/run-v1.json). The runner supplies the clock ID, zero draft counters for ordinary decoding, host samples and input digests. A missing pure prompt interval requires null endpoints and a `missing_reasons.prefill` entry. Preserve draft step accounting in each enabled request. Pin sampler semantics and a deterministic replay for a sampled protocol.
4. To record energy, supply `energy` for prefill, generation and full delivery, and `traces` keyed by trace ID. Each trace uses ordered pairs of nanoseconds and integer milliwatts for integrated power, or the two endpoint counter readings in microjoules. Integration clips each trapezoid to the exact phase and interpolates its edges linearly. Record gross power, idle procedure and uncertainty. Enter a reason for each unavailable channel. Use the same meter and interval definitions throughout a comparison.
5. Declare an engine key, stable color, command, options, immutable binary and library hashes and per-case capability limits. The runner checks dispatch and evidence, then uses the shared aggregation and plotting code. Test malformed output and native interruption before scheduling the full device job.

## Unavailable cases

Freeze a reference file with `ids` and `bytes_hex` for every runnable lane. When every arm in a case has a predeclared capability reason, a hashed file with `{"unavailable":"reason"}` can record why a reference would require unsupported execution. Preserve the input IDs for that case. A comparative point requires a qualifying candidate. The coverage file identifies an isolated control, a missing arm or an unavailable metric.

For [fixed-depth MTP](omnicoder-mtp.md#measure-four-token-proposals) an adapter can supply raw `mtp_steps` per request. The runner computes totals, checks depth and reconciles every output after the anchor. Pin the actual head container for each engine. Record draft and verification durations on each submission, including the final truncated proposal.

For eight measured rounds with four primary engine modes and one historical build, list the historical revision last in the manifest. The scheduler inserts it at positions one through four for the cyclic rounds and mirrors the full order for the next four. Removing the historical build recovers the original four-arm schedule exactly.
