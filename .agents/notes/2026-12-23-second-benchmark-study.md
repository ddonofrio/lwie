# Prepare the benchmark report that follows v0.0.1

[Issue #57](https://github.com/ddonofrio/lwie/issues/57) asked for the v0.0.1 report on the current version, a comparison with v0.0.1 and new README charts. The [study folder](../../benchmarks/results/omnicoder-m5-pro-v3/README.md) now holds the schedule, the device driver, the analysis and the report and README generators. The journal entry is [STOCK-02](../investigations/stock-02.md).

The maintainer chose two rounds and asked to reuse the published llama.cpp values. LWIE 0.0.1 runs again at four control points only. They check that the machine still reproduces the published values, and save about two and a half hours over a complete repetition. The estimate for the device is 5.6 hours.

The parallel driver now also fits the sources with served prediction, embeddings and prefix reuse. It applies the published driver with a few changed lines. Every arm of the current version sets `prefix_snapshots` to 0. The admission rule counts the prediction head and the scratch of shared prompt blocks, and keeps 1 GiB free instead of 2. The pilot adds one prompt of 110,000 tokens.

Validation of the driver: the patched sources at the head of pull request #33 pass `cargo check` for `aarch64-apple-darwin` with a stand-in for the Apple tools, so nothing was linked or run on Metal.

Validation of the first version: the study tests, the shared benchmark tests and a synthetic rehearsal from the published observations to the packaged report and its offline replay, on Linux. The device commands, the builds and the pilot have only been read or tested with a stand-in launcher. Open work: measure, publish and update the README. The merge carries the version change.
