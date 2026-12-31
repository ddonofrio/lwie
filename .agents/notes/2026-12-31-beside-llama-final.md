# Publish the final comparison of Qwen3.5 with llama.cpp

## Problem

The published comparison with llama.cpp has LWIE 0.59.3-beta. The prompt path of Qwen3.5 changed until 0.59.18-beta, so the beta needed the same points at its last measured version.

## Change

- [The report](../../benchmarks/results/omnicoder-m5-pro-v6/report.md) has LWIE 0.59.18-beta beside three rounds of llama.cpp, two of them from the [fourth study](../../benchmarks/results/omnicoder-m5-pro-v5/README.md), with its data and [method](../../benchmarks/results/omnicoder-m5-pro-v6/method.md).
- The two charts of the [README](../../README.md) for llama.cpp come from it.
- The series drops the file cache of macOS when a process has waited a minute for free memory.
- [judge.py](../../benchmarks/results/omnicoder-m5-pro-v6/protocol/judge.py) judges each reply that parts from the one of llama.cpp.

## Validation

123 new processes, none refused. LWIE leads all 172 comparisons of speed, the smallest by 3.9%. It uses more memory in 23 of 129 comparisons, all with the driver of several requests. Five replies part from those of llama.cpp. Four pass the rule of the near tie. One does not: with eight requests of prose, three tokens lie within 0.0053, and the token of the stored llama.cpp reply is the third. The rule stays as it was. An independent review recalculated the values and found gaps in the text only, which are closed.

## Open

The [report of the four engines](../../benchmarks/results/engines-m5-pro/README.md) still takes llama.cpp from the fourth study and changes next.
