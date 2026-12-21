# How LWIE v0.0.1 was measured

[Return to the closing report](report.md) · [Regenerate the measurements](reproduce.md) · [Benchmark tools](../../README.md)

## Scope and reproducibility

These measurements describe loaded OmniCoder-9B Q8_0 requests on one Mac mini. The LWIE adapter uses its public Rust SDK. The stock adapter drives llama.cpp directly. The request starts with formatted token IDs in memory and ends after the native response completes. The harness records first and last token delivery within that interval and model loading separately. CLI startup, tokenization and HTTP transport have their own costs.

### Device and builds

The Mac mini (Mac17,16) has a 15-core Apple M5 Pro, a 16-core GPU and 24 GiB of unified memory. The system ran macOS 27.2.1 (26B131), Metal 4, AC power and the system power defaults. Each job held the same machine lock, with `caffeinate -i` keeping the host awake. The [build procedure](reproduce.md) identifies the compiler flags, the process environment and the commands for the original schedule, its continuation and both parallel studies. The manifests list the exact hashes of the executable, linked libraries, target model and draft weights.

| Component | Source revision | Execution |
| --- | --- | --- |
| llama.cpp | [7b923e60](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf) | Apple clang 21, Release, BLAS, Metal, GPU offload and Flash Attention |
| LWIE v0.0.1 | [a8eb13d0](https://github.com/ddonofrio/lwie/commit/a8eb13d0255e0100f3be0251149dcc1d5dc3f376) | Rust 1.100.1, LLVM 23.1.5, locked release build, automatic module selection |
| Earlier LWIE | [b2ce914b](https://github.com/ddonofrio/lwie/commit/b2ce914ba8efe926723bb76070576975bec55ff0) | Same compiler and target, independently rebuilt for the 100K comparison |
| Runner | [a8eb13d0](https://github.com/ddonofrio/lwie/commit/a8eb13d0255e0100f3be0251149dcc1d5dc3f376) | Experiment v1, run v1 and figures v1, with the [study scripts](reproduce.md) |

Stock uses six CPU threads, a batch of 2,048 and a microbatch of 512. LWIE uses one host thread and the module selects the Metal dispatch, FP16 prompt path and attention readers. Both use FP16 K/V storage. Concurrency counts independent requests sharing a model. Each request owns its prompt, recurrent state, K/V history, output budget and delivery clocks.

### Inputs and exactness

**1K means 1,000 formatted input IDs.** The [fixture builder](protocol/inputs.py) reads the Rust compute sources at [7dca923c](https://github.com/ddonofrio/lwie/commit/7dca923cfb1d4f71e8897e10d3e1e8323409f3c5), in sorted path order. It reserves the user and assistant delimiters and the length of the coding task before selecting the corpus slice. Each task asks for 512 explicit numbered Rust checks, with the first three supplied as an assistant prefix. The measured draft acceptance describes that structured continuation. The prose and interview fixtures have their own prompts and assistant prefixes.

The first input starts at the beginning of the corpus. Each additional lane advances the start by 12,000 corpus tokens and receives its own lane identifier. The longer slices can share text. Each lane still processes its entire prompt with a separate native state and zero prefix-cache hits. The [content comparison](protocol/diagnostics.py) adds a dedicated prose input and a dialogue input.

All arms share the original OmniCoder tokenizer, target tensors and greedy decoding with seed 0. Generation ends at an end-of-generation ID or the budget. The acceptance check requires **1,024 actual output tokens**. A stock reference process generates the full output twice, first on the ready model and again after native reset. The runner compares every output ID and decoded byte with the stored reference for that exact input and capacity. Each source record includes the prompt digest. A divergent attempt retains its native output and the first mismatch for replay.

Both LWIE MTP visits on the 10K dialogue input diverged from stock at zero-based token index 770 and byte offset 3258. The same-model LWIE replay with MTP disabled matched the complete LWIE MTP output in both visits. The exact cause remains unresolved. The original conversation rows and the separate replay are diagnostic evidence. The code and prose workloads supply the comparable MTP acceptance outputs. [Conversation parity replay](data/results/conversation-replay.json)

The instrumented score probe reproduced the original output streams and verified the shared 10,000 prompt IDs and 770 preceding output IDs. Stock ranked token 49813 ahead by 0.00114059 logit units. LWIE ranked token 29262 ahead by 0.00374413. Each engine reproduced its score bits on first use and after reset. The probe verifies the score difference at this position. The causal layer or operation remains unresolved. [Diagnostic instruments and replay](diagnostic/README.md)

### MTP and default dispatch

The [model identity check](../../omnicoder-mtp.md) covers the 427 original OmniCoder tensors and 15 compatible Qwen3.5 prediction tensors. llama.cpp reads the combined GGUF. LWIE reads the original model and a separate prediction block. Stock feeds the prompt to the draft head. LWIE uses automatic head context and a vocabulary that starts with 16,384 rows and adds distinct context IDs. The target model verifies proposals. The experiment uses fixed-depth MTP with prompt lookup and other speculation disabled.

The first target ID anchors generation. Each full verification receives four proposals. At the end, the remaining output budget limits the submitted count. Each step records proposals, acceptances, rejections, fallback and bonus tokens, plus draft and verification time. Accepted drafts per verification uses total accepted drafts divided by actual verification calls. Draft acceptance fraction uses total accepted drafts divided by total submitted drafts. Counting accepted drafts alone keeps the anchor and target-issued tokens out of both numerators.

The [separate paired qualification](../paired-0.0.1/report.md) establishes the default eligibility of first-projection reuse and five-bit vocabulary screening. The projection cache targets ordinary paired decoding. The five-bit screen targets the recommended sampling configuration. Greedy measurements evaluate the full target vocabulary. The [parallel driver](parallel/series.py) checks the selected options and dispatch counts for the eligible paths.

### Matched experiments and concurrency

Each comparison uses the same capacity on both sides. The original manifest reserves 131,072 positions per sequence. It contains 44 single-request coding comparisons across the four modes, four prose and interview MTP cells, one earlier-build history cell and 16 concurrent slots. At admission, the two-lane reservation needed 20,370,301,248 bytes including its safety margin. Available pages represented 17,789,288,448 bytes. The original SDK benchmark example accepts one sequence. The [original ledger](data/evidence/m5-omnicoder-v2/runs.jsonl.gz) retains those 16 unsupported slots in both visits.

Two independent manifests measure parallel requests. Both repeat the single-request controls through the same instrumented adapters as their concurrent cases. The pair study reserves 51,200 positions per lane for 50,000 input IDs and 1,024 outputs. It measures one and two lanes in each of the four modes. The scaling study reserves 12,288 positions per lane for 10,000 input IDs and 1,024 outputs. It measures one, two, four and eight lanes in each mode. The controls reuse lane 1 with newly verified references at the matching capacity. The 131,072-position single-request measurements remain a distinct series.

The [SDK benchmark client](parallel/sdk/benchmark.rs) passes a batch of independent prompts through one resident engine. The [measurement module](parallel/native/parallel.rs) uses the pinned native sequence API, records each prompt interval and releases the first outputs at a shared barrier. Ordinary generation advances the active lanes jointly. With MTP, a complete target verification needs up to five rows of shared scratch. The eight-row kernel alternates full verifications across active lanes and completes rollback before transferring the scratch. The [stock adapter](parallel/stock/adapter.cpp) records batched native work and lane membership for each phase. Stock can compute a full draft internally before truncating a final submission. The measured duration includes that work. These are measurements of the instrumented resident paths. The implementation and per-lane traces make the scheduling differences explicit.

### Timing definitions

All endpoints use host `CLOCK_MONOTONIC` nanoseconds. Each measured process performs a first loaded visit and then a full replay after native reset. The second request clock starts before the reset. Analyze the visits separately. For a batch, all requests share an arrival time. The [lane checks](parallel/shapes.py) require a shared interval of active generation beyond the first and final outputs.

| Metric | Measurement boundary |
| --- | --- |
| Prompt processing | Sum of input counts divided by elapsed time from the earliest native prefill start to the latest prefill end. Stock ends at synchronized logits. LWIE includes its fused greedy selection. |
| Time to first token | Shared elapsed time from batch arrival through the last of the lanes’ first outputs. The first interval reports the median of the per-lane gaps from first to second output. |
| Generation | Sum of output intervals divided by elapsed time from the earliest first token to the latest last token. Each 1,024-token response contributes 1,023 intervals. |
| Completed requests per hour | Number of completed requests times 3,600 divided by the shared batch duration in seconds. This describes the tested request shape. |
| Full-request speedup | Matched stock llama.cpp duration with MTP off divided by the measured duration at the same input length, capacity, concurrency and visit. A value of 1× marks equal duration. |
| Memory efficiency | Generation rate divided by peak process resident memory in GiB over that generation interval. The sampler targets a 50 ms cadence and timestamps each sample. Whole-run peaks and Metal allocations are separate quantities. |

### Controls and uncertainty

The [pilot](data/evidence/m5-omnicoder-v2-pilot/experiment.json) exercises automatic and explicit dispatch at 100K and the four decoding paths at 10K. The original matrix records its admission decisions, completed controls and warm-ups. For the eight-round 10K and 20K code results, eight identical stock controls run in ABBA then BAAB order. The calibration limit is four seconds for each of full duration, prefill, generation and time to first token, separately by visit. Each eligible mode has a warm-up. The original controller inserts 30 seconds between measured processes and uses cyclic arm orders followed by their reversals.

The archived original ledger contains 228 visits. The separate short continuation contains 82 visits, covering one round at 30K through 110K and the 10K prose and interview MTP cases. The 100K round includes the earlier LWIE revision. The two capacity-matched parallel studies add 48 more visits in one round per workload. The short plans schedule the measured round only. All plans record power, thermal state, memory pressure and clock drift. A power-source change, abnormal pressure, thermal warning, clock reversal or drift change above 100 ms triggers an exclusion. The ledgers preserve these decisions.

The [analysis](../../tools/aggregate.py) resamples the complete eight-round datasets 10,000 times with seed 424242. The 10K and 20K code intervals are 95% paired bootstrap intervals. The timing gate for those rounds requires a consistent direction, noise within four seconds and noise at most one fifth of the absolute median saving. The audit tables retain the original qualifications and numerical observations. Each single-round point represents one measured process per mode and visit. The publication panels are descriptive and mark their sample sizes. Confidence intervals and directional qualification apply only to the eight-round datasets.

### Instrument limits

The host provides component counters. Tokens per joule would require a calibrated trace of gross whole-Mac energy synchronized to the same generation interval. That measurement channel was unavailable for this campaign. The technical ledgers preserve its null fields and reason.
