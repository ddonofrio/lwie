# Benchmark results

- [LWIE v0.0.1 on Apple M5 Pro](omnicoder-m5-pro-v2/README.md) compares embedded LWIE with stock llama.cpp across context sizes, native concurrency and multi-token prediction.
- [Second OmniCoder study](omnicoder-m5-pro-v3/README.md) prepares the same comparison on the current version and against v0.0.1. Its measurements are pending.
- [Paired generation qualification](paired-0.0.1/report.md) records output verification, timing resolution and the decision about the two defaults.
- [SDK and service overhead](sdk-2026-12-20.md) compares the standalone Metal path, embedded SDK and HTTP delivery.
- [OmniCoder MTP weight identity](omnicoder-mtp-identity.json) records the tensor and tokenizer checks behind the [MTP protocol](../omnicoder-mtp.md).
