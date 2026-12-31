# LWIE: export path for token-level uncertainty (MVP plan)

Plan only. Repository `/home/user/lwie`, `main` at `fb37050`, version `0.59.18-beta`. Nothing was built, run or changed.

Path shorthands: `C/` = `modules/apple-m5-pro/qwen3.5/compute/src/`, `P/` = `modules/apple-m5-pro/qwen3.5/plugin/src/`.

Evidence labels: **Read** = I read the code at the cited lines. **Inferred** = follows from what I read; not executed. No time or memory figure here was measured by me.

## 1. Recommendation in brief

1. **Two independent per-request switches on `/v1/chat/completions`, both off by default.**
   - `logprobs: true` with `top_logprobs: 0..20` (OpenAI names): records for every GENERATED token.
   - `lwie_prompt_logprobs: true` (extra field; vLLM calls its own `prompt_logprobs`): records for every READ token.
2. **One new compute method, no new kernel.** `NativeModel::scores()` returns the exact raw score of all 248,320 tokens after any completed step. It reuses the device step that `every_score` already runs in production (`C/native_sampling.rs:185-209`).
3. **Asking requests leave the fast paths; they do not change them.**
   - Generated side: the request does not draft. It runs the plain loop that already exists (`P/metal.rs:514-518`) and calls `scores()` after each step.
   - Read side: the request resets the session and reads the prompt one plain step per token, calling `scores()` after each.
4. **All arithmetic on the scores (log-softmax, rank, entropy, margin, top N) and the phase tag live in one new pure-Rust file in the plugin**, written and tested on Linux now.
5. **Records travel in the module's final result** (no interface change), and the daemon places them in the reply. Streaming requests get them in one chunk before the finish chunk.
6. **Per-token draft (MTP) information is not in the MVP.** It is not cheap: it needs edits inside the drafted loop.

Biggest risk: the read side costs about 35 to 40 ms per prompt token (inferred) and, in the simple form, re-reads the whole conversation on every request with no prefix reuse and no cancellation. See section 7.

## 2. A. Generated side (Qwen3.5 module)

### A1. Where the vocabulary scores are computed

- **Read.** A plain step ends in `encode_selection` (`C/forward.rs:74-86`). The default build has `vocab-prune`, so a step does **not** produce a full score row.
  - Greedy: `vocab_prune::encode` (`C/vocab_prune.rs:118-140`) scores exactly only the rows whose bound reaches a cutoff; `lwie_vocab_exact_kept` writes `-INFINITY` for the others (`C/vocab_prune.metal:151-166`). The host reads back 4 bytes, the token ID (`C/native_model.rs:1360-1372`).
  - Sampled: `encode_top` with `k` seeds (`C/vocab_prune.rs:149-163`), then the host reads the top area (at most 1,024 candidates) in `read_sampled_token` (`C/native_sampling.rs:273-304`), with a second selection if needed.
- **Read.** The form is a device buffer of 248,320 `f32` (`work.logits`, `C/output.rs:16-22`), finite only for kept rows. Sizes: `C/qwen35.rs:46-49`.
- **Read.** Token path: `State::run` (`P/metal.rs:387-531`) calls `model.prompt(input)` (498), then either the plain loop (514-518) or `stream_mtp` (500-513). Each ID goes through `Delivery::token` (`P/delivery.rs:33-53`) to `emit.token(id, bytes)` (`module-api/src/lib.rs:238-241`), then the daemon worker (`daemon/src/worker.rs:225-264`) and the HTTP loop (`daemon/src/http.rs:622-663`).

### A2. Order of the sampling stages

All stages run on the host over exact raw scores. The device row is never modified.

| Order | Stage | Where |
| --- | --- | --- |
| 0 | Grammar or declared-output mask: drops candidates the rule refuses | `sample::choose_admitted`, `C/sample.rs:261-285`; called from `C/native_sampling.rs:234-270`; rule set at `P/metal.rs:416-418` |
| 1 | Penalties (presence, frequency, repeat, over `penalty_last_n`) | `penalize`, `C/sample.rs:163-167`, inside `survivors` 172-198 |
| 2 | top-k | `survivors`, `C/sample.rs:172-198` |
| 3 | top-p | `after_top_p`, `C/sample.rs:201-213` |
| 4 | min-p | same block |
| 5 | Temperature | `distribution`, `C/sample.rs:308-315` |
| 6 | Draw with `uniform(seed, absolute position)` | `draw` 325-336, `uniform` 144-152 |

- **Read.** The file header states the order and that top-p and min-p judge untempered scores (`C/sample.rs:1-16`).
- **Read.** Temperature 0 without a rule uses no sampler: device argmax. Temperature 0 with a rule goes through the sampler with `highest(params)` (`P/metal.rs:212-223, 413-415`).
- **Read.** With thinking on, a rule is active during the reasoning too: it refuses the tokens that end a reply (`modules/grammar/README.md`).
- **Inferred, useful.** The OmniCoder profile has `top_k: 20` and penalties off (`profiles/omnicoder-9b.json`). With `top_logprobs: 20` the raw top 20 plus the request's parameters determine the sampler's real distribution offline, when no rule is in force.

### A3. Drafts (MTP)

- **Read.** A verification pass computes the full score row of every column: `Pass::Archive` projects the whole vocabulary (`C/speculate.rs:949-954, 1193-1208`). The rows are readable through `spec.logits(i)` (`C/speculate.rs:681`) until the next command. The device check `C/sampling_check.rs:97-168` compares such a row with a plain step's selection bit for bit.
- **Read.** The rows are not available where tokens are emitted. `stream_mtp` hands the caller only `emit(token)` (`C/mtp_session.rs:1415-1541`, emit loop at 1504-1508). Reaching the rows, or which token was a draft, means editing that loop.
- **Read.** What the draft knows on the host: token IDs only (`read_drafts`, `C/mtp_session.rs:747-755`). Its scores cover a vocabulary subset and stay in device scratch. Acceptance is known per cycle inside the loop (`keep`, `carried`, `use_lookup`); the result carries totals only (`result["speculation"]`, `P/metal.rs:522-524`).
- **Conclusion.** Draft acceptance per token is a host-only follow-up of about 30 lines inside `mtp_session.rs`; it changes no arithmetic but touches fast-path code, so it needs maintainer approval and a device check. The draft's own score is not cheap. Neither is in the MVP.
- **Read.** Speculation arithmetic is switched on once at load when a head is found (`P/metal.rs:289`; `C/native_model.rs:540-548`: from then on plain steps read attention with the pass's arithmetic). The plugin README states that verified tokens are the ones plain steps select. **Inferred:** a request that skips drafting emits the same token IDs as one that drafts. This needs a device check.

### A4. Simplest exact whole-vocabulary log-softmax

- **Read.** `every_score` (`C/native_sampling.rs:185-209`) sets the top area's cutoff to `-INFINITY`, runs `encode_top_all` (`C/vocab_prune.rs:189-195`) and reads `work.logits`. With that cutoff `lwie_top_exact_kept` scores every row exactly (`C/select_top.metal:104-120`), with the same lane order and FMAs as the full projection (`C/vocab_prune.metal:120-140`). It needs only the final normalized row of the last step and the bounds the step left in the arena. Cost: one extra command buffer, no new device memory.
- **Read.** It is already used after a rule leaves too few candidates (`C/native_sampling.rs:261`) and, in a device check, after plain steps and after a blocked prompt (`C/prompt_forms_check.rs:~215-240`).
- **Plan.** Add `pub fn scores(&mut self) -> io::Result<Vec<f32>>`: the same device step, the row returned in ID order, `Counts::whole` untouched (so the counters of a normal request stay comparable). `every_score` itself is `pub(super)` and sorts the whole vector, which is wasteful here.
- **Plan.** The host computes in `f64`: `logprob[i] = x[i] - max - ln(sum(exp(x - max)))`; entropy in nats; rank counted with the sampler's order (score descending, then smaller ID: `C/sample.rs:128-132`); margin = first minus second logprob; top N.
- **Oracles that exist.**
  - Full rows of a verification pass (`C/sampling_check.rs:97-168` pattern): bit-equal reference for `scores()`.
  - The whole-vector reference sampler in the tests of `C/sample.rs` (from line 338): pure Rust.
  - `benchmarks/fidelity.py:192` `log_softmax` and the logits-dump format in `benchmarks/qwen4-fidelity.md`.
  - llama.cpp probe at the pinned commit (`.agents/investigations/parity-01.md`): agreement within about 0.001 to 0.004 logit units at a near tie, so a tolerance, not bit equality.

## 3. B. Read side

### B5. Final-layer rows during the prompt

- **Read.** No. Prompt blocks stop the last layer at its K/V unless they feed a prediction head (`C/prefill.rs:639-641, 818-819`). The end pass computes final rows for the last 2 to 16 positions but selects only after the last (`C/native_hybrid.rs:1712-1722`; `C/speculate.rs:958-967`).
- **Read.** The 14 prompt forms are all fast-path variants (`C/prompt_forms.rs:49-56`); three of them change rounding.
- **Read.** A plain step computes the final normalized row at every position (`C/forward.rs:109-144`). `greedy(&[id])` with one ID always takes the plain route: exact passes need 2 or more IDs and blocks need 17 (`C/native_model.rs:1202-1205, 1233-1238`; `C/prefill.rs:22-23`).
- **Plan (simplest correct).** `set_sampling(None)`, `reset()`, then for each prompt token `greedy(&[id])` followed by `scores()`. The row after position `p` scores the token at `p + 1`. Position 0 has no record. Set sampling and the rule just before the last prompt token: a rule set earlier fails with "Sampling history out of step" because its reply start is `input.len()` (`C/native_sampling.rs:86-99`).

### B6. Prompt cache and resume

- **Read.** `begin` resumes only at copies taken at full-block ends of the previous prompt, only on the hybrid FP16 path (`C/native_prefix.rs:89-131, 160-177`; `C/prefix.rs:43-73`; "Only the hybrid prompt path resumes", `C/native_model.rs:1303`). State left by generated tokens never serves a prompt (plugin README). So each agent request re-reads from the last boundary: the old prompt's tail, the previous reply and the new tool result.
- **Read.** With a resume at position `r`, positions before `r` are not recomputed, and nothing recomputes the row that predicts token `r`.
- **Plan R1 (MVP).** An asking request skips `begin`, calls `reset()` and reads everything serially. Every prompt position from 1 is scored on every request with the same arithmetic. Analysis removes duplicates by absolute position. `reset` clears the prefix copies and IDs (`C/native_model.rs:1115-1128`), so the next request safely starts afresh (**inferred** from `begin`, lines 97-105).
- **Later, not MVP (R2).** Keep the plugin's own copy of the last scored prompt. Read the shared prefix `input[..S]` on the unchanged fast path with `begin` and `prompt`; the selection after position `S - 1` gives the row for token `S`, so there is no gap. Read only the new tail serially. This is the state normal generation already produces (plain steps after a blocked prompt). It cuts the cost to the new tokens of each request, but the same position is then conditioned on slightly different rounding in different requests.

### B7. Rough cost (all inferred)

- Plain step: about 31 ms (`PLAIN_STEP_MS`, "measured plain steps took 30.6 to 32.1 ms", `C/mtp_session.rs` near 1243).
- Whole-vocabulary scoring: 248,320 × 4,096 bytes ≈ 1.0 GB read. The code's own figures give 3.2 ms for an exact vocabulary step and about 215 to 245 GB/s (`C/mtp_session.rs:925-930`): about 3 to 5 ms, plus a command buffer.
- Host arithmetic over 248,320 values in `f64` and 20 decodes: about 2 to 4 ms.
- **Generated token:** about 37 to 40 ms, 25 to 27 tokens/s; about 2.5 to 4 times slower than drafted generation (README: 98.8 tokens/s at 125K, provisional).
- **Read token:** about 35 to 40 ms against about 1 ms in blocks (README: 907.6 tokens/s): 30 to 40 times slower. Under R1 a 10,000-token prompt takes about 6 minutes on every request.

## 4. C. Plumbing

### C8. How records reach the host (interface v1)

| Option | Change | Verdict |
| --- | --- | --- |
| 1. Final result: the module adds `logprobs` and `prompt_logprobs` to the JSON it returns | None to the interface or SDK. The SDK forwards unknown request fields and returns the result as is (`sdk/src/lib.rs:395-419`). Precedent: `native_timing` (`P/metal.rs:420, 526-529`) | **Recommended** |
| 2. One record beside each token through the output callback with a reserved ID | No layout change; precedent `Emit::vector` (`module-api/src/lib.rs:243-246`). Changes the contract, the worker and `Event` | Later, if per-chunk streaming is wanted |
| 3. Interface v2 with a new callback | New symbol; both modules, SDK and fixture (`module-api/DEVELOPMENT.md`) | Too large |
| 4. Pack values into the token bytes | Breaks the exact-bytes contract | Reject |

Limits of option 1: records are lost when a request fails, and a streaming client receives them at the end. I found no size limit on the result in `module-api/src/lib.rs`.

- **Read.** The worker returns the module's result with `tail` and `timing` added (`daemon/src/worker.rs:286-313`), so new keys reach `Event::End(stats)` unchanged.
- **Plan.** Advertise a module feature (for example `token-scores`) in `describe` (`P/lib.rs:176-185`) and refuse the request when the loaded module lacks it, as `declared-output` does (`sdk/src/lib.rs:56-68`). Otherwise Qwen4 would silently return no records.

### C9. Where the daemon puts them

- **Read.** `translate` refuses `logprobs` today (`daemon/src/http.rs:253-267`). It serves `/v1/completions` and, through `messages.rs:363, 518`, the Anthropic Messages route. Replies write `"logprobs":null` (`daemon/src/http.rs:514, 516, 681`).
- **Plan, request.** For `chat` only: accept `logprobs` (boolean), `top_logprobs` (0 to 20, only with `logprobs`) and `lwie_prompt_logprobs` (boolean); copy them to the top level of the engine request, not into `overrides`. The other routes keep refusing.
- **Plan, non-streamed reply.** Fill `choices[0].logprobs` (`daemon/src/http.rs:680-681`) with `{"content":[...]}`. Each item has the OpenAI fields `token`, `bytes`, `logprob`, `top_logprobs` and LWIE extras `lwie_id`, `lwie_position`, `lwie_rank`, `lwie_entropy`, `lwie_margin`, `lwie_phase`. Read-side records go in a top-level `lwie_prompt_logprobs`, in columns: `first_position`, `ids`, `text`, `logprob`, `rank`, `entropy`, `margin`.
- **Plan, streamed reply.** At `Event::End` (`daemon/src/http.rs:636-655`) send one chunk built with `Reply::chunk` (512-523) that carries `choices[0].logprobs` with an empty delta, before the finish chunk; put `lwie_prompt_logprobs` on the same chunk.
- **Phase tag.** The module tags each record `thinking`, `text`, `tool_call` or `end`. It must be the module: for Qwen3.5 the daemon leaves reasoning and answer together in `content` (`daemon/src/reasoning.rs`; daemon README), and the plugin withholds tool-call text (`P/tools.rs:78-108`). The tracker mirrors `Calls`: thinking until `</think>` when the request thinks (`P/metal.rs:207-209`), `tool_call` from the first `<tool_call>` after the reasoning (`P/tools.rs:16-19`). Both marks are single special tokens in this vocabulary (`P/metal.rs:101-116`).
- **Alignment.** One record per token ID, in emission order, with the token's own bytes. The list covers every generated token, so it holds tool-call tokens and the end token that `content` does not show. That differs from OpenAI, where the list matches `content`; say so in the daemon README. Analysis aligns by token index, not by text delta: worker text is reassembled UTF-8 with stop-string holding (`daemon/src/worker.rs:225-264`), and `lwie_details: true` already gives one chunk and ID per token (`daemon/src/http.rs:593, 628-635`).
- **Open choice.** Field name and shape for the read side: LWIE columns under an `lwie_` name (my recommendation: small, no false claim of vLLM compatibility), or vLLM's `prompt_logprobs` name with vLLM's per-position dictionaries.

### C10. Off unless asked, zero cost when off

- **Design.** The plugin reads the fields once in `State::run` into an `Option`. When it is `None` the request runs today's statements: same `begin`, `prompt`, drafted or plain loop. The pattern exists: a rule is `None` unless the request declares output (`P/metal.rs:88-99, 408-418`). The compute crate gains a method that a normal request never calls; no kernel, pipeline, buffer or setting changes. The daemon adds two field lookups per request and nothing per token; `Event` and the token queue are unchanged.
- **Proof on Linux.** Tests that a request without the fields produces the same engine request and the same HTTP body as before, and that `"logprobs":false` or `null` is still accepted (`daemon/src/tests.rs:159`).
- **Proof on the Mac.** With the change built in and the fields absent: the same token IDs, the same `sampling_counts()` and the same `speculation` totals as `main` on the reference prompts; then an A/A time comparison on the steady testbed if the maintainer asks for a speed claim (`AGENTS.md` rule 6).

## 5. D. Tests and operations

### D11. What CI runs where

- **Read.** `scripts/check` runs on macOS and Ubuntu (`.github/workflows/check.yml`): Python tests, documentation check, `cargo fmt`, `clippy`, `build`, `test --workspace`, the `module-api` boundary example, `scripts/service_test.py` with the fixture module, and the Qwen4 compute tests.
- **Read.** Qwen3.5 compute tests run only on Darwin. On Linux CI runs only the `pipelines` tests in eight feature sets (`scripts/check`, last block).
- **Read.** Linux compiles and tests: `module-api`, `sdk`, `daemon` (in-process tests with a fake worker, `daemon/src/tests.rs`), `modules/grammar`, `scripts/fixture`, and the plugin's pure files (`delivery.rs`, `tools.rs`, `template.rs`, `embeddings.rs`).
- **Read.** macOS on Apple silicon only: `P/metal.rs` (`P/lib.rs:17-18`), `C/native_model.rs` and its children. Every device check is `#[ignore]` and needs `LWIE_TEST_GGUF` (and `LWIE_MTP_GGUF`) on an idle M5 Pro (`docs/install.md:187`; compute `DEVELOPMENT.md`).
- **Read.** The Mac-only code cannot be type-checked on Linux: `compute/build.rs` calls `xcrun` for the `aarch64-apple-darwin` target.

### D12. Correctness tests

| Test | Compares | Inputs | Tolerance | Where |
| --- | --- | --- | --- | --- |
| Statistics | New functions against a plain second implementation | Small hand rows, random rows, ties, a row of 248,320 values | Sum of probabilities within 1e-9; values within 1e-12; ranks and IDs exact | Linux |
| Phase tracker | Tags against the scripts already used for `Calls` | Thinking on and off, tools on and off, several calls | Exact | Linux |
| HTTP shape | Reply and stream against expected JSON; absent fields give today's body; other routes refuse | Fake worker, fixture module with synthetic records | Exact | Linux |
| `scores()` row | Against the full row of a verification pass for the same state | `python_decode_3000.py`, `quijote_3000.txt` fixtures | Bit-equal | Mac |
| Pruned against full | Each finite score a normal step leaves against `scores()` | Same | Bit-equal | Mac |
| Selection | Argmax of the row equals the greedy token; a sampled token lies inside the sampler's candidates of the row | Same, fixed seeds | Exact | Mac |
| No side effect | Token IDs with `logprobs` on and off; head loaded and not | Reference prompts, greedy and sampled | Exact | Mac |
| Invariance | Records for a fixed prefix do not depend on temperature or seed | Same prefix, several settings | Bit-equal | Mac |
| Read side | Serial records against pass rows; against llama.cpp at the pinned commit | A known text of about 3,000 tokens | Bit-equal; then a tolerance agreed first (`modules/DEVELOPMENT.md`), given logit differences near 1e-3 | Mac |
| Consistency | Logprob of a reply token when generated against the same token re-read in the next request | A two-turn conversation | Close, not equal (different path); report the distribution | Mac |

### D13. Operations for the Mac run

- **Read.** Start: `./lwie -m omnicoder` (README). Context defaults to 102,400 and is a load-scope setting, changed with `-c` and only by ejecting and loading again (`cli/README.md`; `docs/install.md`). Resident memory is about 12 GiB at the default context on the 24 GB Mac (plugin README).
- **Read.** Profile `max_tokens: 1024` is the output limit of each request unless the request sends `max_tokens` or `max_completion_tokens` (`daemon/src/http.rs:282-306`; `sdk/src/config.rs:137-153`), and never more than capacity minus prompt (`module-api/src/lib.rs:70-83`). Writing Pong will probably need more: the harness should send its own limit.
- **Read.** Profile `seed: 0` is a fixed seed used by every request unless the request sends `seed`. `-1` draws a new seed and the result reports it (`sdk/src/config.rs:128-135, 233-235`). The draw depends only on the seed, the absolute position and the scores (`C/sample.rs:144-152`), so the same prompt and seed repeat the same reply. For three different runs the harness sends `seed` 1, 2, 3 (or the launcher's `--seed`).
- **Read.** Request overrides accepted: temperature, top_p, top_k, min_p, max_tokens, penalties, penalty_last_n, seed, enable_thinking (`daemon/src/http.rs:282-298`).
- **Inferred.** Memory: the slow path allocates no device buffer. The host holds one 1 MB row at a time. Records cost about 1 to 1.5 KB of JSON per generated token with 20 alternatives and about 50 to 100 bytes per read token.
- **Inferred.** With `lwie_prompt_logprobs` the prompt is read with plain-step arithmetic, so at a near tie a reply can differ from a normal run with the same seed.
- **Read.** A streamed request sends an empty change every 2 s while the prompt is read (`daemon/src/http.rs:24, 618-621, 664`). A non-streamed request is silent. One engine thread serves all requests (`daemon/src/worker.rs`), and a module cannot notice a cancelled client until it emits a token.

### D14. Repository rules for the branch

- **Read (`AGENTS.md`).** State scope, acceptance tests and risks; write the failing test first; keep reference inputs and numerical behavior, with maintainer approval before changing any (rule 3). One reviewable change; the most capable model designs and approves, the general-purpose model implements, every pull request gets a peer review (rule 4). English documentation, guides, parent index and a dated note in `.agents/notes/` in the same commit (rule 5). Hardware claims need evidence on the device, times on the steady testbed (rule 6).
- **Read (`modules/DEVELOPMENT.md`).** "Changes that could affect output or speed require explicit maintainer approval before implementation." Agree on any numerical tolerance before testing.
- **Read (`DEVELOPMENT.md`, Releases).** Raise the minor version for a feature in the change merged to `main`, keeping `-beta`; update the workspace and compute manifests, lock files and README together. Nothing is needed while the work stays on a branch.
- **Read (`.agents/investigations/README.md`).** An investigation gets a journal entry with status Open before implementation. I found no earlier entry on token probabilities, entropy or uncertainty. PARITY-01 and QWEN4-11 are the nearest precedents (score probes, teacher-forced logits).
- **Rule 1, "Performance by default".** It governs what a module does with its defaults: every measured gain with the same output is on by default. A per-request diagnostic that is off by default and leaves the default path untouched does not conflict, provided C10 is shown. A slower mode that changes a default would conflict.
- **Read.** Pull request template: Problem, Change, Tests, Performance / Evidence, Notes (`.github/PULL_REQUEST_TEMPLATE.md`). Hooks run `scripts/check` before commit and push (`lefthook.yml`).

## 6. Design: changes by file

| File | Change | Lines (rough) | Testable without the Mac |
| --- | --- | --- | --- |
| `P/logprobs.rs` (new, pure Rust) | Request parsing; statistics in `f64`; phase tracker; record building | 180 + 150 of tests | Yes |
| `P/lib.rs` | `mod logprobs;`; feature name in `describe` | 3 | Yes |
| `daemon/src/http.rs` | Accept and forward the fields for chat; place records in the reply and in one stream chunk | 60 to 90 | Yes |
| `daemon/src/tests.rs` | Shape, refusal and "absent means unchanged" tests | 80 to 120 | Yes |
| `sdk/src/lib.rs` | Refuse when the module lacks the feature | 10 + test | Yes |
| `scripts/fixture/src/lib.rs`, `scripts/service_test.py` | Synthetic records through the real HTTP service | 25 + 35 | Yes |
| `C/native_sampling.rs` | `pub fn scores()` sharing the device step of `every_score` | 25 | No |
| `C/sampling_check.rs` | Ignored device checks of D12 | 60 to 90 | No |
| `P/metal.rs` | Read the option; skip drafting when asked; record after `prompt` and after each step; serial prompt read when asked; add the result keys | 70 to 100 | No |
| Docs | Daemon README, plugin README, compute README, dated note, journal entry | text | Yes |

Order of work: first the Linux part (contract, statistics, daemon, fixture), which can be reviewed now. Then the Mac part, kept thin so that the first compile on the Mac has little to fix. Generated side before read side.

Also worth five lines: echo the sampling parameters in force and whether a rule held the reply, once per reply, so that analysis does not depend on the profile file.

Kept in mind, not designed: greedy only inside a tool call. The hooks exist: sampling parameters can change between steps with `set_sampling` (`C/native_sampling.rs:54-72`, history kept), and the phase tracker says when a call starts. `set_sampling` clears the rule, which must be set again.

## 7. What needs the Mac

1. Compiling `scores()` and the `P/metal.rs` changes at all.
2. Every Mac row of D12, with `LWIE_TEST_GGUF` and `LWIE_MTP_GGUF` on an idle machine.
3. The zero-cost proof of C10 (same IDs and counters; A/A times on the steady testbed if required).
4. Real per-token cost of both sides, to size the runs and the harness timeouts.
5. The llama.cpp comparison, if the maintainer wants an outside reference.
6. The three agent runs.

## 8. Risks and unknowns

1. **Read-side cost under R1.** It grows with the conversation and repeats on every request. If a run reads 80,000 prompt tokens in total, that is about 50 minutes of reading per run (inferred). Requests stay silent for minutes; the harness's own timeouts may fire; a cancelled request keeps the engine busy until the read ends. R2 is the planned answer if this is too slow.
2. **Mac-only core written blind.** `scores()` and the loop cannot be compiled here. The bounds and top area that `scores()` relies on are left by the previous step; I read that `every_score` is used after greedy steps, sampled steps and blocked prompts, but did not run it.
3. **Same tokens with and without drafting** rests on the module's stated invariant. If a device check finds a difference, the generated-side mode changes the reply and the comparison with normal runs weakens.
4. **Read-side mode changes prompt arithmetic**, so replies may drift from the fast path at near ties. The values are exact for the plain-step path, which is the module's reference arithmetic.
5. **Draft information is absent** from the MVP.
6. **Reply size.** Several megabytes of JSON for long replies with 20 alternatives; I found no limit but did not test one.
7. **OpenAI shape deviations** (list covers tokens outside `content`; one chunk at the end when streaming). Fine for our harness; a strict client may object.
8. **Not known from this repository:** which route and options the LittleWhale harness uses (streaming, tools, `max_tokens`, `seed`, timeouts), and whether it can keep unknown reply fields. The other investigator covers it.
9. **Not read in detail:** `daemon/src/messages.rs`, `daemon/src/responses.rs`, `modules/research.md`. Line numbers marked with `~` are approximate.

## 9. Verified by reading, and inferred

- **Verified by reading:** every statement marked Read, with its lines: the selection path, the stage order, what passes and blocks compute, the prefix rules, the interface, the SDK pass-through, the daemon's request and reply code, CI, the profile and the repository rules.
- **Inferred, not run:** all costs and sizes; that `scores()` is valid after every kind of step; that a request without drafts gives the same IDs; that a reset followed by single steps leaves the prefix cache safe for the next request; that the top 20 determine the sampler's distribution under the OmniCoder profile.
- **Not done:** no build, no test, no device run, no change to any repository.
