# Publish the two series of the beta

## Problem

The beta closes with one complete series of Qwen3.5 beside llama.cpp (#283) and one of Qwen4 beside Splash (#95), both on one frozen commit. The README still showed charts of 0.41.0-alpha and 0.58.1-alpha.

## Change

- [The Qwen3.5 report](../../benchmarks/results/omnicoder-m5-pro-v5/report.md) and [the Qwen4 report](../../benchmarks/results/qwen4-beside-splash-v2/report.md) measure `49b680a8`, 0.59.3-beta, on 30 December 2026.
- The performance section of the [README](../../README.md) keeps its structure and its eight charts, now from these reports. The Qwen3.5 study draws each of its four alone, and its program writes the section.
- [The new texts](../../benchmarks/tools/new_texts.py) of a series grow when refused processes have read the spare ones. Two processes refused for heat had read those of 129,000 tokens, and the series stopped before its last process.

## Validation

- Qwen3.5: 192 of 192 processes accepted. LWIE leads every comparison of speed. Its memory is at most 1.00 GB above llama.cpp, with one request of 50,000 tokens in the driver for several requests. The offline rebuild gives the same bytes.
- Qwen4: LWIE leads every point of speed up to 129,000 tokens. The peak of its process is at most 0.79 GB above Splash. Fidelity passes: 95.65% to 95.92% of the first choices in four replays, and a mark of 94.51%.
- The GPU reached 99 and 100 °C in the first two tries of Splash's first process with 129,000 tokens, and the testbed refused both. The third passed at 96 °C under the same conditions.

## Open

The checks of the launcher on the M5 Pro stay in [issue #334](https://github.com/ddonofrio/lwie/issues/334).
