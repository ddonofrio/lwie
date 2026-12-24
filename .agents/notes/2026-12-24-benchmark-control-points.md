# Record the second benchmark run and its failed control points

The [second study](../../benchmarks/results/omnicoder-m5-pro-v3/README.md) ran both rounds at `c079d8c`. LWIE 0.0.1 processed prompts up to 10.7% faster than in its published study, so 13 of 48 control checks failed. The published values cannot carry a comparison of prompt or request time. The report is kept as preliminary and the README charts stay unchanged. [STOCK-02](../investigations/stock-02.md) holds the finding and the next step.

Validation: the offline replay reproduces 242 of 242 files byte for byte, and the release checksums match.
