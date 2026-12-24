# Publish the second benchmark study and its control points

The [second study](../../benchmarks/results/omnicoder-m5-pro-v3/README.md) ran both rounds at `c079d8c`. LWIE 0.0.1 processed prompts up to 10.7% faster than in its published study, so 13 of 48 control checks failed. Part of each gain in prompt and request time over the published values may come from the machine. The maintainer chose to publish these rounds. The report states the shift in its opening, and the README repeats it above the prefill and request charts. [STOCK-02](../investigations/stock-02.md) holds the finding and the next step.

The [method](../../benchmarks/results/omnicoder-m5-pro-v3/method.md#repeated-values) now defines one round that repeats llama.cpp and v0.0.1 beside control points of the current version. It is ready and has not run.

Validation: the 21 study tests pass on Linux. On the Mac, the offline replay reproduces 242 of 242 files byte for byte, and the release checksums match.
