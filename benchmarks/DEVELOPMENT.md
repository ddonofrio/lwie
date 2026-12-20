# Developing benchmark tools

Follow the [project workflow](../DEVELOPMENT.md). Use Python 3.11 or newer and install [the pinned dependencies](requirements.txt) in a virtual environment. From the repository root run

```sh
PYTHONPATH=benchmarks python -B -m unittest discover -s benchmarks/tests
```

Preserve each published schema and its interpretation. For a changed contract, introduce a new schema version with a validator, fixture and explicit tests for the accepted version. Link a protocol change to its parent with a fresh experiment ID. Keep measured, synthetic and diagnostic results distinct.

Test clock ordering, reset accounting, output lengths, unsupported cases, failed attempts, energy coverage and draft reconciliation independently. Test actual overlap using shared monotonic timestamps. The generation energy metric uses gross whole-system energy over exactly the interval measured for generation. The memory denominator is peak process RSS in that same interval.

## Fixture and offline validation

Run `PYTHONPATH=benchmarks python -B -m tools.pack` to rebuild the archive after intentional changes to its [generator](tools/fixture.py). Compare its digest across two runs. Execute `python benchmarks/benchmark.py fixture` in a fresh checkout to verify the archive, both visits and all outputs. CI exercises this path independently of GPU access.

The [runner](tools/runner.py) verifies the full model, executable and library hashes and keeps the file identities fixed across launches. A single writer holds the machine lock inside the experiment store. Use the same store for every job on the device. Host snapshots bracket each process. Report wall-clock drift against the common monotonic clock in nanoseconds. RSS is a sampled peak at a nominal 50 ms interval. Each sample has an actual timestamp. Use a validated synchronized power source for gross whole-system energy.
