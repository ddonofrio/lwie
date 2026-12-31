# Refresh the report of the four engines with the final llama.cpp series

## Problem

[The report of the four engines](../../benchmarks/results/engines-m5-pro/report.md) took llama.cpp from the fourth study, measured beside an older LWIE, and showed one value of LWIE on Qwen3.5 beside both llama.cpp and oMLX. The [final comparison with llama.cpp](../../benchmarks/results/omnicoder-m5-pro-v6/report.md) is published, and it times the first request of a new process while the comparison with oMLX times the request after a short one.

## Change

- `SOURCES` of [compare.py](../../benchmarks/results/engines-m5-pro/protocol/compare.py) names the final study, so llama.cpp has the median of its three rounds.
- LWIE on Qwen3.5 has one version in both studies. Its values stand beside each engine from the study of that engine alone: the tables have one group for llama.cpp and one for oMLX, and the list of points where LWIE does not lead compares in the same way.
- The [method](../../benchmarks/results/engines-m5-pro/method.md) states how each study times its request.
- The charts of the four engines keep their design. The program writes every figure and the report again.

## Validation

A new test checks that LWIE's value beside a rival is the one of that rival's study and equals its published chart. The tests of the program run in GitHub's checks.
