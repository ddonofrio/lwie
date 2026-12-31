# Benchmark results

<a id="speed-is-being-measured-again"></a>

## Which speeds are final

**The three comparisons of the beta are complete, and their reports are closed: [Qwen3.5 beside llama.cpp](omnicoder-m5-pro-v6/report.md) and [Qwen3.5 beside oMLX](omnicoder-omlx-m5-pro/report.md), of 31 December 2026, and [Qwen4 beside Splash](qwen4-beside-splash-v2/report.md), of 30 December.** They hold the current speeds of LWIE.

**Why other speeds are provisional.** Four earlier reports also come from the steady testbed: the Qwen3.5 reports of [26](omnicoder-m5-pro-v4/report.md) and [30 December](omnicoder-m5-pro-v5/report.md) and the Qwen4 reports beside Splash of [27](qwen4-m5-pro/report.md) and [28 December](qwen4-beside-splash/report.md). They measure older versions. Treat every other speed in this repository as provisional, unless its page says that it was measured on the steady testbed. On 25 December 2026 the Mac mini with M5 Pro gave different speeds to the same binary depending on what had run before. With Qwen4 at 32,000 tokens, LWIE took 12.6 s to the first token after 180 s of rest, 14.2 s right after another LWIE process and 15.0 s right after a Splash process. Splash took 12.3, 13.9 and 14.9 s. The GPU ran at about 1,610 MHz after the rest and between 1,435 and 1,540 MHz after another process. The cause is heat: the GPU slows at about 101 °C, before the automatic fan speeds up. New figures come from the [steady testbed](../steady.md), which holds the clock and refuses the runs that slow down.

The speed reports and charts of Qwen3.5 were withdrawn that day, because their runs controlled neither the rest nor the program before each process. Their raw data, checksums, methods and programs stay for the audit. The Qwen4 figures stay beside the decisions they led to, marked as provisional. Token agreement and memory allocation compare or count, and use no clock.

**Where the raw runs are.** Each report has the data of its figures beside it. The raw files and programs of the short measurements before the beta, about 43 MB, are on the permanent branch [`benchmark-raw-data`](https://github.com/ddonofrio/lwie/tree/benchmark-raw-data/benchmarks/results): `beta-forms`, `omlx-gap/batch-1` and `omlx-100k`.

## Studies

- [LWIE v0.0.1 on Apple M5 Pro](omnicoder-m5-pro-v2/README.md) holds the data of embedded LWIE and stock llama.cpp across context sizes, native concurrency and multi-token prediction.
- [Second OmniCoder study](omnicoder-m5-pro-v3/README.md) holds the data of LWIE 0.5.0-alpha with the same workloads.
- [Third OmniCoder study](omnicoder-m5-pro-v4/README.md) measures LWIE 0.41.0-alpha and llama.cpp side by side on the steady testbed, with one to eight requests. The points of several requests come from LWIE 0.49.0-alpha. It has a [report](omnicoder-m5-pro-v4/report.md).
- [Fourth OmniCoder study](omnicoder-m5-pro-v5/README.md) is the first complete series of the beta, 0.59.3-beta: one revision, speed and memory together, up to 125K tokens and with several requests of prose. It has a [report](omnicoder-m5-pro-v5/report.md).
- [Fifth OmniCoder study](omnicoder-m5-pro-v6/README.md) measures 0.59.18-beta at the same points beside three rounds of llama.cpp. It has the current [report](omnicoder-m5-pro-v6/report.md).
- [OmniCoder in LWIE and oMLX](omnicoder-omlx-m5-pro/README.md) measures the same version beside oMLX, one request at a time from 10K to 125K tokens. It has the current [report](omnicoder-omlx-m5-pro/report.md).
- [LWIE beside llama.cpp, oMLX and Splash](engines-m5-pro/README.md) joins the three comparisons: the four engines in the same charts, with the model that each ran. It has a [report](engines-m5-pro/report.md).
- [The end of the beta](beta-series/README.md) has the short measurements before the two series of the beta, the checklist of the improvements and the runbook.
- [Paired generation qualification](paired-0.0.1/README.md) records output verification and the decision about the two defaults.
- [Splash with Qwen4-35B-A3B on Apple M5 Pro](qwen4-splash-baseline/README.md) gives the speed and memory that LWIE is compared with, and the precision of the figures.
- [The beta and Splash on Qwen4-35B-A3B](qwen4-beside-splash-v2/report.md) is the final series of 30 December, 0.59.3-beta with its default settings: short and rewritten texts, new texts to 129,000 tokens, second turns and fidelity, with [all tables](qwen4-beside-splash-v2/README.md).
- [LWIE with its default settings and Splash on Qwen4-35B-A3B](qwen4-beside-splash/report.md) is the short final series of 28 December, with the second turn of a conversation and [all tables](qwen4-beside-splash/README.md).
- [Long conversations in LWIE and Splash on Qwen4-35B-A3B](qwen4-long-conversation/README.md) has their generation at 100,000 and 129,000 tokens with more replies, on 28 December.
- [LWIE and Splash on Qwen4-35B-A3B](qwen4-m5-pro/report.md) compares both on the steady testbed: generation, first token, whole request and memory from 64 to 129,000 tokens, with [all tables](qwen4-m5-pro/README.md). It measures a commit that joins pull requests, not `main`.
- [The Qwen4 scalar reference against Splash](qwen4-reference/README.md) gives the agreement of LWIE's exact calculation with Splash, and what rounding alone changes.
- [The first plain step of Qwen4 in LWIE](qwen4-plain-step/README.md) gives its agreement with Splash, the time of a step by parts and what the waits between dispatches cost.
- [What the waits between dispatches cost](qwen4-tails/README.md) splits the waits of a Qwen4 pass by kind, and times the forms that start work inside them.
- [Forms of the Qwen4 expert products](qwen4-expert-forms/README.md) gives what each saves in whole passes, and their time beside Splash's kernel.
- [Passes of 1 to 16 rows of Qwen4 in LWIE](qwen4-verify-pass/README.md) gives the cost of a checked row, the agreement of rows of 8 with Splash, and the forms of a pass.
- [What missing experts cost a Qwen4 reply in LWIE](qwen4-miss-cost/README.md) gives the first 256 tokens of a new process with and without a store filled by earlier replies, and the reads.
- [Cheap forms of the Qwen4 prediction block](qwen4-own-block/README.md) gives what the model's own block adds to the draft's first guess, and what it may cost.
- [Qwen4 with speculation, LWIE beside Splash](qwen4-speculation/README.md) gives the speed of both in alternating runs, the fidelity of the same passes, and the choices of the loop side by side.
- [Prompts of Qwen4 in LWIE](qwen4-prompt/README.md) gives the first token from 40 to 99,000 tokens, before and after the faster kernels, the time of each stage, and the agreement with Splash by the prompt route.
- [New prompts of Qwen4 and their rows on the SSD](qwen4-prompt-rows/README.md) gives the first token of a text that was not read before, with and without what hides the wait for its n-gram rows.
- [Qwen4 after prompts of 8,000 and 32,000 tokens](qwen4-long-context/README.md) gives the agreement with Splash there, of replies and of the prompt's own rows, and the time and memory of passes up to 97,000 tokens.
- [Dense products with a whole head in each threadgroup](qwen4-dense-heads/README.md) keeps the program behind the times of QWEN4-73.
- [Dense products of a Qwen4 prompt](qwen4-prompt-products/README.md) gives the time of each form beside Splash's kernels, and what the fastest saves in whole prompts.
- [The reused start of a Qwen4 prompt](qwen4-prefix-reuse/README.md) gives the first token of a second turn beside a whole prompt, what the copies of the state cost generation, and the check of their bits.
- [Qwen4's memory beside Splash's](qwen4-memory/README.md) gives the peak of a request up to 32,000 tokens, before and after three tables stay in their files, and the rate of both forms.
- [Routed experts of a Qwen4 prompt](qwen4-prompt-experts/README.md) gives the time of each form beside Splash's kernels, and what the fastest saves in whole prompts.
- [SDK and service overhead](sdk-2026-12-20/README.md) records output checks and memory of the standalone Metal path, embedded SDK and HTTP delivery.
- [Splash's predictions on Qwen4](qwen4-splash-baseline/reference.md) are the reference for LWIE's fidelity, with the noise of Splash against itself and the pass mark.
- [OmniCoder MTP weight identity](omnicoder-mtp-identity.json) records the tensor and tokenizer checks behind the [MTP protocol](../omnicoder-mtp.md).
