# LWIE v0.0.1 benchmark data

This folder holds the measurements of OmniCoder-9B Q8_0 on Apple M5 Pro through the LWIE Rust SDK and stock llama.cpp: the individual matrix, the 50K and 10K parallel studies, fixed-depth MTP and the earlier LWIE revision. Its speed report was [withdrawn](../README.md#speed-is-being-measured-again) on 25 December 2026. The repeated measurement takes its prompts, reference outputs and drivers from here.

Read the [method](method.md) for the weights, controls and timing boundaries, the [reproduction guide](reproduce.md) to verify the evidence, and the [development guide](DEVELOPMENT.md) to maintain it.

## Output checks

Every measured lane had to match the stock reference in all its token IDs and bytes. The code and prose workloads matched. The 10K conversation diverged in both LWIE MTP visits, at output token 770 and byte 3258: stock chose token 49813 and LWIE 29262. LWIE gives the same 1,024 IDs with MTP disabled, so drafting is not the cause. A probe found the two candidates in opposite order by 0.00114 logit units in stock and 0.00374 in LWIE, repeatable in each engine. The layer responsible is unknown. [Replay](data/results/conversation-replay.json) · [Diagnostic](diagnostic/README.md)

## Memory

Metal allocation of LWIE 0.0.1 after the first request, GB. The stock adapter records no Metal allocation. The summaries hold the process memory of both engines. Each value is `stats.gpu_allocated_bytes.median` of the first visit in the [individual](data/results/summary.json), [50K](parallel-data/results/pair/summary.json) and [10K](parallel-data/results/scale/summary.json) summaries.

| Workload | Capacity per lane | MTP off | MTP on |
| --- | ---: | ---: | ---: |
| One request, 10K to 110K | 131,072 | 14.53 | 15.49 |
| Two requests of 50K | 51,200 | 13.58 | 14.44 |
| Eight requests of 10K | 12,288 | 13.99 | 15.39 |

## Data and sources

- [Individual cell table](data/results/cells.csv) and [summary](data/results/summary.json)
- [Parallel coverage index](parallel-data/results/coverage.json), [50K pair summary](parallel-data/results/pair/summary.json) and [10K scaling summary](parallel-data/results/scale/summary.json)
- [Individual release index](data/evidence/release.json), [evidence volumes](data/evidence/volumes.json) and [checksums](data/SHA256SUMS)
- [Parallel release index](parallel-data/evidence/release.json), [evidence volumes](parallel-data/evidence/volumes.json) and [checksums](parallel-data/SHA256SUMS)
- [Weight identity](../../omnicoder-mtp.md), [paired default qualification](../paired-0.0.1/README.md) and [benchmark protocol](../../README.md)
- [Parallel measurement tools](parallel/README.md)
