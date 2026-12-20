# Developing benchmark tools

Follow the [project workflow](../DEVELOPMENT.md). Use Python 3.11 or newer and install [the pinned dependencies](requirements.txt) in a virtual environment. From the repository root run

```sh
PYTHONPATH=benchmarks python -B -m unittest discover -s benchmarks/tests
```

Preserve each published schema and its interpretation. For a changed contract, introduce a new schema version with a validator, fixture and explicit tests for the accepted version. Link a protocol change to its parent with a fresh experiment ID. Keep measured, synthetic and diagnostic results distinct.

Test clock ordering, reset accounting, output lengths, unsupported cases, failed attempts, energy coverage and draft reconciliation independently. Test actual overlap using shared monotonic timestamps. The generation energy metric uses gross whole-system energy over exactly the interval measured for generation. The memory denominator is peak process RSS in that same interval.
