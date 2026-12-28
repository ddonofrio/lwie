# Measure one, two and four Qwen3.5 requests again

The scaling charts join two LWIE versions: eight requests come from 0.49.0-alpha and the others from 0.41.0-alpha. [again.py](../../benchmarks/results/omnicoder-m5-pro-v4/protocol/again.py) now measures one, two and four requests of 10K with the build that gave the points of eight, so one build gives the whole line. The Qwen3.5 engine has the same code from that build to this version: only its tests changed.

All 14 processes were accepted, with every token equal to the reference. The new values repeat those of 0.41.0-alpha within about 1%. The report, the scaling charts and the README take them, and the report keeps the values that they replace.

The README command of [publish.py](../../benchmarks/results/omnicoder-m5-pro-v4/protocol/publish.py) now writes only the section of this model, so the Qwen4 section beside it stays as it is. A test compares the README with what the command writes.

The report says which columns the later program leaves empty: memory and the interval between the first two tokens.
