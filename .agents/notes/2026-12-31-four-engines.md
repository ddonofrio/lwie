# Join the four engines in one report

## Problem

LWIE has a closed comparison with each of llama.cpp, oMLX and Splash, in three reports. The maintainer asked for one report with the four engines in the same charts.

## Change

- [The report](../../benchmarks/results/engines-m5-pro/report.md) draws the four engines together: the point where LWIE's lead is largest, the speeds by prompt length, LWIE's lead over each engine, the kinds of text and the memory. It has the tables and every chart of the three comparisons.
- The engines ran different models: llama.cpp and oMLX ran OmniCoder-9B and Splash ran Qwen4-35B-A3B. LWIE stands beside each with the same model, and the report and its [method](../../benchmarks/results/engines-m5-pro/method.md) say so. The maintainer chose to show them in one chart.
- LWIE on Qwen3.5 has the values of its newest measured version, 0.59.18-beta, also beside llama.cpp, which was measured beside 0.59.3-beta. The method states what differs.
- [compare.py](../../benchmarks/results/engines-m5-pro/protocol/compare.py) reads the published data of the three studies and writes the figures and the report. It measures nothing.

## Validation

The tests of the program compare its values with the published charts of the studies and its output with the committed report. They run in GitHub's checks.

## Open

The series of llama.cpp beside 0.59.18-beta is running. When it is published, its folder replaces the one in `SOURCES` and the program runs again.
