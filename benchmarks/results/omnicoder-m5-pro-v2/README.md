# LWIE v0.0.1 benchmark results

Read the [benchmark report](report.md) for OmniCoder-9B Q8_0 on Apple M5 Pro. The report compares loaded requests through the LWIE Rust SDK and stock llama.cpp. It covers the individual matrix, capacity-matched 50K and 10K parallel studies, fixed-depth MTP, and the earlier LWIE revision. The figures keep first use and native reset separate.

Read the [measurement method](method.md) for the weights, controls, timing boundaries and uncertainty. Follow the [reproduction guide](reproduce.md) to verify the evidence and regenerate the figures and report. Follow the [development guide](DEVELOPMENT.md) to maintain the release.

## Results and sources

- [Individual figure index](data/results/index.md), [cell table](data/results/cells.csv) and [summary](data/results/summary.json)
- [Parallel coverage index](parallel-data/results/coverage.json), [50K pair summary](parallel-data/results/pair/summary.json) and [10K scaling summary](parallel-data/results/scale/summary.json)
- [Individual release index](data/evidence/release.json), [evidence volumes](data/evidence/volumes.json) and [checksums](data/SHA256SUMS)
- [Parallel release index](parallel-data/evidence/release.json), [evidence volumes](parallel-data/evidence/volumes.json) and [checksums](parallel-data/SHA256SUMS)
- [Weight identity](../../omnicoder-mtp.md), [paired default qualification](../paired-0.0.1/report.md) and [benchmark protocol](../../README.md)
- [Conversation replay](data/results/conversation-replay.json) and [target score diagnostic](diagnostic/README.md)
- [How to maintain the release](DEVELOPMENT.md) and [parallel measurement tools](parallel/README.md)
