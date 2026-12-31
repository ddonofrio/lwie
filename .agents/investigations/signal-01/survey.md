# Token-level uncertainty as an agent signal: what already exists

Survey of 31 Dec 2026 for the hypothesis "an agent (model plus harness) that can see the model's perplexity does better work, because patterns in it announce a failure". Figures were read from each paper's page on that day and not re-derived; several are single-run or workshop results. Lines marked (memory) were not re-read today.

Terms: the per-token quantity is the surprisal, `-log p(token)`. Perplexity is `exp` of its mean over a span. Entropy is the spread of the whole next-token distribution; margin is the gap between the first and second candidates.

## 1. Two signals

| | What the model generates | What the model reads |
| --- | --- | --- |
| Truth to compare with | None. Only confidence: probability of the chosen token, entropy, margin. | The real next token. A true error: its log-probability, its rank, its distance from the model's favourite. |
| Where it applies | Thinking, visible text, tool-call arguments. | The user's prompt and, above all, tool results: how much the world's answer surprises the model. |
| Prior work | Large. | Small, and almost none for agents. |

## 2. Generated-side confidence as a failure predictor

Raw averages are weak; the sequence carries more.

- **Short answers:** plain sequence probability and perplexity match costly sampling methods; on long outputs they collapse (0.71 vs 0.26 on the benchmark's own score). [LM-Polygraph benchmark, TACL 2025](https://aclanthology.org/2025.tacl-1.11.pdf).
- **Code, one shot:** 17 signals on four 7-8B code models, best AUROC 0.60-0.70, none above 0.70. Passing and failing programs both average above 0.90 token confidence: failures are often confident. Instruction tuning raised certainty on failing code. [Characterizing Overconfident Failure, 2026](https://arxiv.org/pdf/2610.11300).
- **Code, calibration:** raw token probability is badly calibrated (above 90 % average probability, 52 % of completions passed); rescaling helps completion and synthesis, not repair, and does not transfer across tasks. [Spiess et al.](https://arxiv.org/html/2402.02047v4).
- **Code, by structure:** entropy summarised per statement type and nesting depth, upper quantiles: AUROC 0.71 vs 0.68 for global statistics; conditionals carry the most signal, comments and imports none. [Structure-Aware Uncertainty, Dec 2026](https://alphaxiv.org/abs/2612.22031).
- **Agents, raw:** on tau2-bench, mean NLL and entropy give AUROC 0.47-0.62; "several estimators perform close to random". [Oh et al., UQ in LLM Agents, 2026](https://arxiv.org/html/2602.05073v2).
- **Agents, propagated over steps:** per-step token entropy weighted by how far the step drifted from the task: AUROC 0.63-0.81 by task, up to 0.19 above the best baseline and level with it in one cell. [SAUP, ACL 2025](https://arxiv.org/html/2412.01033v1). Content tokens only, plus repetition and tool-coherence terms, max over steps: 0.74-0.81 in the cells quoted; most failures flagged in the first 20 % of the trajectory. [TRACER, 2026](https://arxiv.org/html/2602.11409v1). Related: [UProp](https://arxiv.org/html/2506.17419v1).
- **The series itself, learned (his second hypothesis):** top-20 log-probabilities per token as a time series into a small recurrent network: 0.67 overall F1 vs 0.43 for non-temporal aggregates of the same data; one detector per model, weak transfer. [HALT, 2026](https://arxiv.org/html/2602.02888). Entropy profile of a reasoning trace (early/middle/late means, slope): AUROC up to 0.81, and 0.80 from the first 300 tokens; weak and noisy on a second task. [Tracing Uncertainty in Reasoning, 2026](https://arxiv.org/pdf/2605.07776). Change-point detection (CUSUM) on per-token features: alarm about 11 tokens after onset, but recall about 0.3. [Quickest Detection of Hallucination Onset, 2026](https://arxiv.org/pdf/2606.12476). Also [entropy production rate from top-k logprobs](https://arxiv.org/pdf/2509.04492).
- **Asking the model instead (verbalized confidence):** coding agents predicting their own success: AUROC 0.51-0.64, estimates of 61-77 % against real rates of 22-35 %. [Agentic Uncertainty Reveals Agentic Overconfidence, 2026](https://arxiv.org/html/2602.06948). Small models' stated step confidence stays at 95-100 % at the error step (AUROC 0.50-0.56). [Steer on Injected Uncertainty Tokens, 2026](https://arxiv.org/pdf/2611.31228). Log-probability signals beat stated confidence in [UALA](https://arxiv.org/pdf/2401.14016). Small models rank their own answers about as well as large ones: [2609.39478](https://arxiv.org/pdf/2609.39478).
- Sampling several answers and measuring their agreement ([semantic entropy, Nature 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11186750)) is stronger on long text but costs several generations per step.

## 3. Read-side surprise

- **Prompt perplexity predicts task performance:** lower-perplexity prompts work better (memory). [Gonen et al., 2023](https://aclanthology.org/2023.findings-emnlp.679).
- **As a failure predictor for code it is weak:** six end-of-prompt signals (entropy, margin, mean NLL): mostly 0.52-0.62, best 0.70. [Characterizing Overconfident Failure](https://arxiv.org/pdf/2610.11300).
- **Surprise cuts the stream into events** for long-context memory. [EM-LLM, ICLR 2025](https://arxiv.org/abs/2407.09450).
- **Tool results screened for prompt injection:** an entropy change-point monitor on tool output, AUROC 0.92-0.99, catches fluent attacks that perplexity filters miss; false alarms on benign text of the same form. [Entropy Signatures, NeurIPS 2026 workshop](https://neurips.cc/virtual/2026/168214).
- **A second model reads the agent's output:** a 4B draft model scores the agent's reasoning and action tokens (surprisal, gap to the draft's favourite, entropy), split by phase, 50 features, logistic regression: AUROC 0.77 on SWE-Bench Verified, against 0.57 for stated confidence and 0.65-0.68 for plain token probability. Phase separation alone is worth 0.06. [Draft-Model Gate, NeurIPS 2026](https://arxiv.org/pdf/2609.05274).
- **Not found:** the generating model's own surprisal at a tool result used as an agent control signal. TRACER explicitly does not compute it (it uses embedding distance between call and observation); Oh et al. write an observation term into their formulation but implement nothing. About 25 searches; absence is not proof.

## 4. Feeding the signal back

| Action | Result | Source |
| --- | --- | --- |
| Call a tool only when uncertain; else answer; else ask a human | HotpotQA exact match 32.0 to 38.2 with 403 tool calls instead of 2,114 | [UALA](https://arxiv.org/pdf/2401.14016) |
| Retrieve when a token of the next sentence is improbable | (memory) | [FLARE](https://arxiv.org/abs/2305.06983v2) |
| Second pass with a report of the uncertain tokens and their alternatives | Self-reported: 78 % to 95 % of a reasoning model's quality; triggers on 31 % of queries; thin evidence, inconsistent numbers | [Entropy-Guided Loop](https://arxiv.org/html/2509.00079v1) |
| Veto an action before it runs, replan with a hint | Errors -6 to -8 points, tokens -14 to -19 %, but task success did not rise (49 to 44 % on SWE-Bench Verified) | [Draft-Model Gate](https://arxiv.org/pdf/2609.05274) |
| Resample the high-uncertainty steps of a coding agent | pass@1 up to +15.6 points, 1.2-3.0x latency; workshop paper, no detail | [Uncertainty-Aware Self-Correction](https://iclr.cc/virtual/2026/10016345) |
| Route the riskiest edits to a larger model | Long-horizon tasks: 53-57 % of the gap recovered with 12-13 % of the cloud calls; SWE-bench: 9 % | [Structure-Aware Uncertainty](https://alphaxiv.org/abs/2612.22031) |
| Defer to a larger model on token-uncertainty quantiles, not means | (memory) | [Language Model Cascades, ICLR 2024](https://arxiv.org/abs/2404.10136) |
| Stop thinking when entropy after the end-of-thinking token settles | Tokens -13 to -21 %, same accuracy; never settles on unsolvable questions | [EAT](https://arxiv.org/html/2509.26522v1) |
| Inject a low-confidence tag at the error step | Models do react: recovery 2-21 % to 8-38 %. A tag on a correct step costs up to 18 points. Break-even detector precision 28-67 % by model | [Steer on Injected Uncertainty Tokens](https://arxiv.org/pdf/2611.31228) |
| Carry stated confidence in memory, reflect only when low | Claimed gains, no figures on the page | [Agentic UQ](https://arxiv.org/abs/2601.15703) |
| Ask the user when the request, not the action, is uncertain | Clarification F1 +36 to +73 % over baselines; prompt-only | [Uncertainty Decomposition](https://arxiv.org/html/2606.19559) |
| Show programmers the low-probability tokens | Did not help; a model of likely edits did (memory) | [Vasconcelos et al.](https://arxiv.org/abs/2302.07248v3) |
| Switch sampler on entropy and its variance | No rigorous evaluation found | [entropix](https://github.com/xjdr-alt/entropix) |

Not found: a harness that splits a task, or declares it will not succeed, on this signal.

## 5. What servers expose

| Server | Generated tokens | Prompt tokens |
| --- | --- | --- |
| llama.cpp server | `n_probs` top-N per token, `post_sampling_probs`, OpenAI-style `logprobs` | No |
| mlx-lm server | `logprobs`, `top_logprobs` (1-10) | No |
| Ollama | `logprobs`, `top_logprobs` in its own and its OpenAI-compatible API (in the source; its compatibility page still lists it as missing) | No |
| vLLM | `logprobs`, `top_logprobs` | `prompt_logprobs` (per prompt token, -1 for the whole vocabulary) |
| OpenAI | `logprobs`, `top_logprobs` on Chat Completions; reasoning models refuse or half-support it (users' reports, no official statement) | Only the legacy `echo` |
| oMLX | Nothing in its README | No |
| **LWIE** | **Refused.** `daemon/src/http.rs` (`translate`) answers "This route does not support logprobs"; replies carry `"logprobs": null` | No |

LWIE detail (Qwen4 module read, Qwen3.5 not): the module interface hands the host a token id and its bytes and nothing else (`module-api/src/lib.rs`, `Frame.output`), so an export needs an addition there. The device already selects up to 128 best scores per row (`MOST_KEPT`, `output.rs`) and has a kernel for the weight of the whole vocabulary (`output/select.metal`), so exact log-probabilities are within reach. Research tooling already records the top 20 odds per token (`reference/record.rs`, `benchmarks/guess_odds.py`). The draft's own scores and whether the target accepted each guess exist for every token. Not checked: the prompt pass. Scoring every read position needs the output head there, which a prompt pass normally skips, so the read signal has a cost that the generated one does not.

LittleWhale: none of its own code asks for or reads log-probabilities (matches only in `vendor/`). Custom providers are reached on Chat Completions (`docs/providers-and-models.md`), so OpenAI's `logprobs` / `top_logprobs` shape is the natural wire format.

## 5b. Sampling by segment: greedy inside the tool call

The maintainer's idea (31 Dec 2026): the engine takes the most probable token whenever it is writing a tool call, and samples as usual elsewhere. It removes the luck of the draw exactly where precision matters (a tool name, a path, a number). A variant to measure in the experiment.

- **Exactly this, as a feature of a server or a harness: not found** (six searches; absence is not proof).
- **Temperature per generated span exists as a mechanism:** in Microsoft's Guidance each `gen` call takes its own temperature, so a program can sample the prose and take the arguments greedily. [guidance.gen](https://guidance.readthedocs.io/en/latest/generated/guidance.gen.html).
- **Temperature by token type, in code:** high on the first token of a code block, low on the rest; pass@15 from 36.0 to 40.9 on one model, pass@1 about equal to greedy. [AdapT, 2023](https://arxiv.org/html/2309.02772v3).
- **Greedy or sampled, decided per position by a small classifier on hidden states** ("sampling risk"); better quality at equal diversity on math tasks; one classifier per model. [Selective Sampling, 2025](https://arxiv.org/html/2510.01218v1).
- **Common practice is cruder:** temperature 0 for the whole request (tool-use benchmarks such as [ToolFailBench](https://arxiv.org/pdf/2607.04686) and [SchemaFill](https://arxiv.org/pdf/2610.07086) run entirely greedy), or a grammar that forces a valid call. LWIE already has the grammar (`modules/grammar`, held with `strict: true` or `tool_choice: required`); it fixes the form of a call, not its values.
- **Two cautions.** Greedy does not fix a model that is sure and wrong. And greedy has a failure of its own: in ToolFailBench's one ablation (QwQ-32B), sampling changed tool-use compliance by nothing (75.47 vs 75.60 %) while greedy gave more degenerate repetition (34 vs 22 traces per 1,000). Limiting greedy to the short span of a call keeps that risk small.
- LWIE knows when it is inside a call (the `<tool_call>` control tokens, `modules/grammar/src/calls.rs`), so the switch is cheap to build there.

## 6. Judgement

**Plausible, with a ceiling.** That the signal predicts failure is established, at AUROC 0.60-0.70 for averages and 0.72-0.84 once the sequence, the phase (thinking, text, action) and the code structure are used. The intuition "noisy, but patterns appear" is where the field moved in 2026. Two ceilings: a model that is wrong and sure shows nothing, and that is a large share of failures in code; and acting on the signal has mostly saved cost and errors without raising task success, because a false alarm costs real work.

**What is new in this version:**
1. The model's own surprisal at tool results, with a true error, as a control signal. Not found anywhere.
2. Task splitting and "this will not succeed" as the actions. The literature retrieves, asks, defers, routes or vetoes.
3. Engine and harness designed together. Hosted frontier models are closing log-probabilities, so most agent work falls back on stated confidence, which is near chance. A local engine has the real numbers for free.
4. LWIE-specific: the draft already gives a second opinion on every token. The NeurIPS 2026 gate needed a separate 4B model and a second pass for that. Untested whether a draft of the same model family is as informative.

**Most promising signals:** per token, the log-probability of the chosen token, the entropy and the margin, kept as a series and summarised by phase and by tail (upper quantiles, count of low-confidence tokens, maximum), never by a global mean. Content tokens only (identifiers, paths, numbers in tool calls). On the read side, mean surprisal and rank of the real token per tool result, and change-points inside it. The draft's agreement rate. Abnormally low entropy as the mark of a loop (memory). At the launch sampling (temperature 1.0, top_k 20, top_p 0.95) the chosen token's probability mixes the model's doubt with the luck of the draw, so entropy and margin are the cleaner pair.

**Cheapest experiment that can refute it:** record only, act on nothing. One model, one harness, about 200 tasks with an automatic pass or fail, mixed difficulty so that roughly a third fail. Store the series for both signals. Offline, test out of sample whether any feature beats three trivial baselines: output length, number of steps, mean log-probability. Ask how early the signal appears (first 20 % of the run). Go on only if the best detector passes about 0.75 AUROC out of sample and its precision at a usable alarm rate clears the 28-67 % break-even of the injection study; at 0.65 or below, stop. The hypothesis itself needs no LWIE change (mlx-lm or llama.cpp already export the generated side), but the read side and the draft signal do, and all of it needs the Mac, which is busy. This container (4 CPU cores) can only run one-shot tasks on a small model, which the literature has already measured.
