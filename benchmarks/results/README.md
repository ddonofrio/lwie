# Benchmark results

- [LWIE v0.0.1 on Apple M5 Pro](omnicoder-m5-pro-v2/README.md) compares embedded LWIE with stock llama.cpp across context sizes, native concurrency and multi-token prediction.
- [Second OmniCoder study](omnicoder-m5-pro-v3/README.md) measures LWIE 0.5.0-alpha with the same workloads and compares it with the published llama.cpp and v0.0.1 values.
- [Paired generation qualification](paired-0.0.1/report.md) records output verification, timing resolution and the decision about the two defaults.
- [Splash with Qwen4-35B-A3B on Apple M5 Pro](qwen4-splash-baseline/README.md) gives the speed and memory that LWIE is compared with, and the precision of the figures.
- [The Qwen4 scalar reference against Splash](qwen4-reference/README.md) gives the agreement of LWIE's exact calculation with Splash, and what rounding alone changes.
- [The first plain step of Qwen4 in LWIE](qwen4-plain-step/README.md) gives its agreement with Splash, the time of a step by parts and what the waits between dispatches cost.
- [What the waits between dispatches cost](qwen4-tails/README.md) splits the waits of a Qwen4 pass by kind, and times the forms that start work inside them.
- [Forms of the Qwen4 expert products](qwen4-expert-forms/README.md) gives what each saves in whole passes, and their time beside Splash's kernel.
- [Passes of 1 to 16 rows of Qwen4 in LWIE](qwen4-verify-pass/README.md) gives the cost of a checked row, the agreement of rows of 8 with Splash, and the forms of a pass.
- [What missing experts cost a Qwen4 reply in LWIE](qwen4-miss-cost/README.md) gives the first 256 tokens of a new process with and without a store filled by earlier replies, and the reads.
- [Qwen4 with speculation, LWIE beside Splash](qwen4-speculation/README.md) gives the speed of both in alternating runs, the fidelity of the same passes, and the choices of the loop side by side.
- [Prompts of Qwen4 in LWIE](qwen4-prompt/README.md) gives the first token from 40 to 99,000 tokens, before and after the faster kernels, the time of each stage, and the agreement with Splash by the prompt route.
- [Qwen4 after prompts of 8,000 and 32,000 tokens](qwen4-long-context/README.md) gives the agreement with Splash there, of replies and of the prompt's own rows, and the time and memory of passes up to 97,000 tokens.
- [Dense products of a Qwen4 prompt](qwen4-prompt-products/README.md) gives the time of each form beside Splash's kernels, and what the fastest saves in whole prompts.
- [Routed experts of a Qwen4 prompt](qwen4-prompt-experts/README.md) gives the time of each form beside Splash's kernels, and what the fastest saves in whole prompts.
- [SDK and service overhead](sdk-2026-12-20.md) compares the standalone Metal path, embedded SDK and HTTP delivery.
- [Splash's predictions on Qwen4](qwen4-splash-baseline/reference.md) are the reference for LWIE's fidelity, with the noise of Splash against itself and the pass mark.
- [OmniCoder MTP weight identity](omnicoder-mtp-identity.json) records the tensor and tokenizer checks behind the [MTP protocol](../omnicoder-mtp.md).
