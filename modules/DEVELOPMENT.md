# Contributing an inference module

**A module earns acceptance only through its defaults.** Load the model through the public SDK with ordinary options. Match the fastest verified configuration for the device and workload, with chat formatting and generation settings from the [model profile](../docs/architecture/selection.md). Prove the result with automatic selection enabled.

Follow the [project workflow](../DEVELOPMENT.md). Define the target hardware, OS, driver, runtime, memory limits, tokenizer, supported tensor shapes, quantization and context limits. List the exact fixtures for supported and incompatible files. Give each unsupported combination an actionable diagnostic.

## Research method

[How to find a faster way](research.md) covers hypothesis selection, an experiment record, A/A and A/B comparisons, and a worked example. Use it before changing the execution path. Its first step is to read the [investigation journal](../.agents/investigations/README.md), which holds the record of every experiment.

## Required evidence

1. **Compatibility.** Inspect the GGUF metadata and tensor directory before loading weights. Test selection, mismatches and renamed files.
2. **Numerics.** Compare an independent scalar calculation with real device kernels at boundaries, across alignment changes and after repeated calls. Verify geometry, precision, buffer lifetimes and all persistent state.
3. **Integration.** Exercise loading, inference, reset, repeated requests, long contexts, errors, resource release and supported concurrency through the public SDK.
4. **Outputs.** Match every deterministic token ID and decoded byte. Match seeds, sampler semantics and stopping rules for sampled runs. Agree on any numerical tolerance before testing.
5. **Performance.** Time on the [steady testbed](../benchmarks/steady.md). Verify the isolated effect, then measure the complete loaded request. Check initial and reset paths separately, including prompt time, first emitted token, next-token latency, generation rate, total time and memory. Measure loading separately.
6. **Documentation.** Supply a README, local development guide, linked parent index, reproducible tests, the [journal entry](../.agents/investigations/README.md) holding the hypothesis record, and a dated note. Report each result at its measured scope.

When extracting an existing implementation, freeze a reference build and outputs first. Preserve arithmetic, execution order, kernels, cache layout, placement and settings. Changes that could affect output or speed require explicit maintainer approval before implementation. Missing evidence keeps the affected claim open.
