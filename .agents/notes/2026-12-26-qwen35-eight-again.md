# Measure eight Qwen3.5 requests again

LWIE 0.49.0-alpha changes how eight requests share a pass. [again.py](../../benchmarks/results/omnicoder-m5-pro-v4/protocol/again.py) measures those two points again, with MTP off and on, beside one llama.cpp process of each. The summary keeps the values that they replace, and the charts give the new version its own marker and label. Every point and cell names the build that measured it, the earlier joint passes included.

It ran on 27 December at `006c8ea0`, with every process accepted and every output equal to the reference. The report, its four scalability charts and the README now show LWIE ahead in request time in both settings and in generation with MTP on. Generation with MTP off is level. The report keeps the earlier values in a table of its own.
