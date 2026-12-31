# LittleWhale: recording path for the token-uncertainty MVP (plan)

Read-only investigation of LittleWhale (`9c41e8bb`) and of its interface to LWIE (`fb37050`). Nothing was changed, installed, built or run, apart from two read-only `node -e` checks of LittleWhale's own pure functions. It complements `lwie-export-path.md` in this folder (LWIE's side), which I read for the field names.

Paths: `LW:` is `/home/user/LittleWhale/`, `LWIE:` is `/home/user/lwie/`.
Marks: **(R)** read in the code or its documentation, **(I)** inferred, **(U)** unknown, not verifiable here.

One limit applies throughout: `vendor/deepseek/node_modules` is not installed in this container and Node here is 22 (LittleWhale needs 24.22.3 or later, `LW:package.json`). So the library that writes the HTTP body (pi-ai 1.3.0) could not be read. Everything about the exact body pi-ai sends is (U) until one request is recorded.

## 1. Recommendation in brief

1. **Route: a small recording proxy between LittleWhale and LWIE (option b), with LWIE returning the values through its API as the owner sketched.** LittleWhale's code does not change. The proxy is the reader for the MVP; in stage 2 its parser moves into a LittleWhale gateway transform.
2. **The proxy is needed anyway for three request fields.** LittleWhale cannot send `seed` (R), sends no `max_tokens` with Mini Coder on a custom provider (R), and never asks for `logprobs` (R). The proxy adds them and records that it did.
3. **Raw first, derived second.** The proxy writes the request body exactly as sent to LWIE and the response bytes exactly as received, then derives per-token files from them. A parser bug can then be fixed without a new run.
4. **Read-side values by offline replay, not in the live run.** The recorded requests can be sent again to LWIE after the run with `lwie_prompt_logprobs: true` and `max_tokens: 1`. LWIE's plan re-reads the whole prompt at about 35 to 40 ms per token on every asking request (`lwie-export-path.md` B6, B7, inferred there); live, that cost repeats at each step of each agent.
5. **Driver: LittleWhale's web server over its HTTP API, in a throwaway home folder.** It is the product path, and an existing test drives it the same way (`LW:web/tests/e2e/run.e2e.mjs`).
6. **Biggest risk: four silent mismatches between LittleWhale and LWIE that would distort every run** (section 2, A3): a hidden 1,024-token reply limit, the same seed for every request, the thought arriving as visible text, and images sent to a text-only server. Each has a fix that needs no change to LittleWhale's code. Second risk: the unread pi-ai body.
7. **First step that needs no Mac:** LittleWhale → proxy → scripted model. The proxy's recording then shows exactly what LittleWhale sends, which settles most (U) items below.

## 2. A. Mini Coder and how to run it

### A1. What Mini Coder is, and its size

- **(R)** A predefined workflow (`LW:workflows/littlewhale/mini-coder/mini-coder.json`, id `1e0a0140-0000-4000-8000-000000000001`, nodes `user` and `coder`) on a harness (`LW:harnesses/littlewhale/mini-coder/mini-coder.json`, id `1e0a0130-…0001`) on a swarm of four agents (`LW:agents/littlewhale/mini-coder/`), one subagent at a time (`LW:swarms/littlewhale/mini-coder/mini-coder.json`, `parallel: 1`; depth 2).
- **(R)** Agents and tools: lead **Mini Coder** (`subagent`, `present`), **Mini Builder** (`read`, `grep`, `write`, `edit`, `bash`, `subagent`), **Mini Checker** (`read`, `read_image`, `bash`, ten `browser_*`, `subagent`), **Mini Scout** (`read`, `glob`, `grep`, `web_search`, `web_fetch`, `subagent`). All have `models: []`: they run on the workflow's model. Smart Planner is on (`smartPlanner: true`), which adds model requests that are not agent steps.
- **(R)** So one request for Pong produces up to four conversations plus planner requests, all to the same provider. The recorder sees them as one sequence of HTTP requests.
- **(R)** The harness has no limits: no reply limit (`maxOutputTokens: null`, line 110), unlimited retries (`emptyResponseRetries: null` line 117, `modelRetries: null` line 126), stream timeouts of 3,600 s, permission mode off with approvals decided by agents (lines 308-330), OS sandbox required (line 345).

Size, counted from the prompt files and the tool library JSON (characters; the body on the wire may differ slightly):

| Agent | Prompt | Tool definitions | Total | Tokens (I, 3.5 to 4 characters each) |
| --- | --- | --- | --- | --- |
| Mini Coder (lead) | 3,858 | 4,661 | 8,519 | 2,100 to 2,500 |
| Mini Builder | 1,871 | 13,075 | 14,946 | 3,700 to 4,300 |
| Mini Checker | 2,763 | 15,987 | 18,750 | 4,700 to 5,400 |
| Mini Scout | 1,713 | 7,602 | 9,315 | 2,300 to 2,700 |

Not counted (U): the system sections and tools the harness's features add (`leave_pending`, `task_done` and others). Allow 500 to 1,500 tokens more. The first recorded request gives the real figure in `usage.prompt_tokens`.

**Context window: propose 32,768.** Basis (I): the Builder holds about 5,000 tokens of prompt, its thinking, and the whole file once as a `write` call (2,000 to 4,000 tokens) plus edits, about 17,000 at the end of a normal task. The Checker holds about 5,500 plus the file and several page snapshots, each cut at 4,000 tokens (`toolResultMaxSize`, line 186), about 21,000 or more. Compaction starts at 85 % of the window (line 154): 27,800 tokens at 32,768, so a normal run does not compact and the first look is not mixed with compaction. 16,384 is the floor: the Checker would compact after two snapshots. 8,192 is too small to write the file in one call. LittleWhale's own Mini Coder tests use 32,000 (`LW:web/tests/e2e/mini-coder.e2e.mjs:32`).

- **(R)** LittleWhale takes the window from the server's model list, field `context_length` (`LW:web/model-listing.mjs:116`), which LWIE reports (`LWIE:daemon/src/http.rs:205-211`). So the window is set on LWIE at load with `-c` (`LWIE:cli/README.md:75`), not in LittleWhale. LWIE's default is 102,400 (`lwie-export-path.md` D13).

### A2. Ways to run it unattended

| Way | What it is | What it stores | Verdict |
| --- | --- | --- | --- |
| **Web server + HTTP API** | `LITTLEWHALE_HOME=… PORT=… node web/server.mjs` (`LW:web/server.mjs:108-111`), then `POST /api/providers`, `POST /api/runs`, `POST /api/runs/<id>/messages`, poll `GET /api/runs`, `POST /api/runs/<id>/stop` (`LW:web/README.md:535-545`) | Everything a user's run stores: run log folder, traces, sessions, the environment folder with the files made (B4) | **Recommended.** Same code as the product. `LW:web/tests/e2e/run.e2e.mjs:26, 105, 122-125, 229-240` does exactly this against the scripted model. The owner can watch the run in a browser at the same port |
| Engine API from a script | `createEngine({home, features})` and `engine.open(...)` (`LW:engine/index.mjs:67`), with the definition assembled by hand as `LW:engine/e2e/mini-coder.e2e.mjs` does | Sessions only; no run log, no trace | More code, and not what a user runs. Its one advantage (own `features`) matters only for option (a) |
| Command line | None exists for LittleWhale (`LW:package.json` scripts: `setup`, `start:web`, tests, `docs`). `pnpm dsh` in `vendor/deepseek` runs DeepSeek Harness without LittleWhale's features | - | Not available |
| Live acceptance test | `LITTLEWHALE_E2E=live node --test web/tests/e2e/mini-coder-acceptance.e2e.mjs` (`LW:web/DEVELOPMENT.md:33-48`) | Temporary profile and a tuning report | Not suitable as it is: it drives Chrome, sets up OpenRouter, and asks for a falling-block game. Its report code (`LW:web/tests/e2e/mini-coder-report.mjs:127`, `tuningReport`) is useful to the analyst: turns, tool calls, tokens and trouble per agent, from the trace |
| Agent training | `LW:docs/agent-training.md` | `~/.littlewhale/trainings/<id>/` | Unsuitable: needs reference, judge and adjuster models and changes the agent between rounds |

Setup for the recommended way (R): Node 24.22.3 or later, `npm run setup` once (pnpm install and build in `vendor/deepseek`, needs the network), Chrome or Chromium for the Checker's browser tools, the OS sandbox (macOS has it; `LW:web/DEVELOPMENT.md:42-44`). "A workflow has one run in progress at a time" (`LW:docs/runs.md:35`): the three runs go one after another, each stopped before the next.

### A3. The provider, what LittleWhale sends, and what does not match LWIE

**Configuring without the web UI (R).** `POST /api/providers {kind: "custom", name, baseURL, api: "openai"}` (`LW:web/tests/e2e/run.e2e.mjs:105`; fields `LW:web/server.mjs:634`), kept in `<home>/providers.json`. The model is given per run: `POST /api/runs {..., model: {providerId, modelId, name, vendor, providerName, effort}}` (`run.e2e.mjs:229-230`). `api` must be `"openai"`: only then does the gateway parse the stream (`LW:engine/gateway/forwarding.mjs:151-152`).

**Who builds the request (R).** The vendored adapter passes only temperature, reply limit, session id and headers to pi-ai (`LW:vendor/deepseek/packages/llm/llm-pi-ai/src/adapter.ts:473-476`) and refuses `stop` (412-413). pi-ai writes the body. LittleWhale's gateway then applies the fields its features set (`LW:engine/gateway/request-fields.mjs:8`) and each feature's own transform (`LW:engine/compile/index.mjs:158, 216`), and sends it (`LW:engine/gateway/exchange.mjs:240`).

| Field | What LittleWhale sends for `omnicoder-9b` | Mark |
| --- | --- | --- |
| `temperature`, `top_p`, `top_k`, `min_p`, penalties | Nothing. Mini Coder uses family defaults (line 93) and no family matches this id (`unslothFamily("omnicoder-9b")` returns `null`, run here). LWIE's profile applies: 0.6, 0.95, 20 (`LWIE:profiles/omnicoder-9b.json`). LittleWhale would override the profile only for an id it knows (one containing `qwen3.5`, for example) or for settings saved with `PUT /api/models/settings` | R |
| `seed` | Cannot be sent. The sampling map has no seed (`LW:engine/gateway/request-fields.mjs:11`) and a test pins that it is dropped (`request-fields.test.mjs:62-68`) | R |
| `max_tokens` | None. `capOf` returns `null` for a custom provider when the option is `null` (`LW:engine/features/output-token-cap/rule.mjs:29-31`), and the gateway then deletes both spellings (`request-fields.mjs:146`) | R |
| `enable_thinking` | Nothing: sent only for ids containing `qwen3.5` or `qwen3.6` (`LW:engine/features/reasoning/rule.mjs:10, 43`). The profile's `true` applies. A recovery retry may send it off through `chat_template_kwargs`, which LWIE reads (`LWIE:daemon/src/http.rs:312-313`) | R |
| `tools` | Each agent's function tools | R |
| `stream` | `true` | I |
| `tool_choice`, `strict`, `store`, `stream_options.include_usage`, `max_tokens` spelling, developer role, `reasoning_effort`, how earlier thinking is sent back | Written by pi-ai from its compatibility settings (the list is at `LW:vendor/deepseek/packages/llm/llm-pi-ai/src/catalog.ts:248-275`). LittleWhale declares none for a custom provider, only the protocol `openai-completions` (`LW:engine/compile/providers.mjs:44-55`), so pi-ai's own defaults for an unknown address apply | U |
| `x-littlewhale-session`, `-turn`, `-step`, `-purpose` | Set per request by the runtime (`LW:engine/runtime/headers.mjs:39-46`) and **removed by the gateway** before the request leaves (`LW:engine/gateway/forwarding.mjs:88`) | R |

**What it expects back (R).** Thinking as `reasoning_content`, or as a leading `<think>` block in `content`, which the reasoning feature splits (`LW:engine/features/reasoning/rule.mjs:123-131`, `transforms.mjs:47, 55`). Tool calls as OpenAI `tool_calls` deltas. LWIE sends each call whole in one delta at the end, with `finish_reason: "tool_calls"` (`LWIE:daemon/src/http.rs:641-647`), and an empty delta every 2 s meanwhile (617-620); Mini Coder's one-hour timeouts were set for such a server (`LW:.agents/notes/2026-12-22-mini-coder-without-limits.md`).

**Mismatches that would break or distort a run**

| # | Mismatch | Effect | Fix without changing LittleWhale |
| --- | --- | --- | --- |
| 1 | LWIE refuses `logprobs` with HTTP 400 today (`LWIE:daemon/src/http.rs:253-267`) (R) | No values | The LWIE change. Until then the proxy must not add the field |
| 2 | **Hidden reply limit.** No `max_tokens` from LittleWhale, so the profile's 1,024 applies, thinking included (R) | The `write` call holding the game is cut. LittleWhale then retries and repairs a truncated call: the run measures the limit, not the agent | Proxy adds `max_tokens` when absent, or LWIE is loaded with `-n` |
| 3 | **Seed.** Profile `seed: 0`, none from LittleWhale (R) | All three runs draw alike | Proxy adds `seed` |
| 4 | **Thinking as text.** With Qwen3.5, LWIE leaves the thought in `content`, ended by `</think>`, with no opening tag (`LWIE:daemon/README.md:104`; only the Qwen4 module honours `mark_reasoning`, `modules/apple-m5-pro/qwen4/plugin/src/serve.rs:239`). Mini Coder has `thoughtOpenedByTemplate: false` (line 107) (R) | The thought is taken as the answer: it goes into subagent answers, the final message, and back into the history | Preferred: LWIE marks Qwen3.5 reasoning as it does Qwen4's. Else a copy of the harness, made over the API in the throwaway home, with `agentOptions.<agent id>.reasoning.thoughtOpenedByTemplate: true` for the four agents (`LW:engine/features/reasoning/feature.mjs:62, 87`; `plugin.mjs:45`). Whether planner requests are covered is (U) |
| 5 | **Images.** LWIE's model list declares no input kinds, and "a model that declares no input modalities is taken to see" (`LW:engine/features/media-in-context/README.md:22`). LWIE refuses non-text parts with 400 (`LWIE:daemon/src/http.rs:349-357`) (R) | A Checker step that reads a screenshot fails | LWIE lists `input_modalities: ["text"]` (read at `LW:web/model-listing.mjs:118`), or the proxy adds it to the list. Mini Coder then sends a placeholder (`imagesForTextOnlyModels: "placeholder"`) |
| 6 | Template takes "one optional leading system or developer instruction" (`LWIE:modules/apple-m5-pro/qwen3.5/plugin/README.md:9`) | 400 if LittleWhale sends a second system message or one mid-conversation | (U) whether it does. Read the roles off the first recordings; LWIE has a `qwen35-merged-system` template |
| 7 | `strict: true` or `tool_choice: required` make LWIE hold the reply to the schema (`LWIE:daemon/README.md`) | Not a failure, but the values of tool-call tokens would then come from a constrained choice | (U) whether pi-ai sends them. Read off the first recordings |
| 8 | Usage in a stream only on `stream_options.include_usage` (`LWIE:daemon/src/http.rs:594`) | Without it LittleWhale estimates tokens; no failure | (U); proxy can add it |

A seed fixed for a whole run has one more effect: LWIE's draw depends only on seed, position and scores (`lwie-export-path.md` D13), so a retry of an identical request gives the identical reply, and Mini Coder's retries are unlimited. **The proxy should derive the seed per request** (run seed × 100,000 + request number), which stays reproducible.

## 3. B. Recording

### B4. What LittleWhale already stores

- **(R)** `<home>/logs/<log group>/<run id>/`: `run.json`, `events.jsonl`, one `<node>.trace.jsonl` per harness node, `conversations/`, `attachments/`, `shows/`, `pictures/` (`LW:docs/data.md:19`, `LW:docs/schedules-and-logs.md#logs`).
- **(R)** `<home>/dsh/sessions/--<folder>--/<session>/session.v4.jsonl.zstd`: the runtime's session log, one per lead and per subagent (`LW:engine/features/session-store/README.md`). Events: system, user, developer and assistant messages (the assistant's with its stream record and usage), tool calls and results, request headers, retries, compaction, and LittleWhale's own `plugin:littlewhale/*` records.
- **(R)** `<home>/environments/<name>/`: the files the agents made.

**It is not exactly what was sent or received.** (R)
- The trace cuts every string at 20,000 characters and reduces request headers to tool names (`LW:web/trace-log.mjs:15, 47, 85`).
- The session log is written by the runtime, before the gateway rewrites the request and after it rewrites the reply. Nineteen features contribute gateway transforms, among them `tool-aliases`, `tool-texts`, `tool-argument-elision`, `secret-redaction`, `knowledge-injection`, `rolling-drop`, `compaction-strategy`, `reasoning`, `text-tool-calls`, `tool-call-repair`.
- The gateway keeps no body, only a summary per exchange (`LW:engine/gateway/exchange.mjs:165`), given to the client's log at debug level (`LW:engine/index.mjs:156`), which the web server discards (`LW:web/server.mjs:122`).

So LittleWhale's records are the agent's view (who did what, in which turn and step). The exact text the model read and wrote exists only on the wire.

### B5. Where the request is built and the reply parsed

- **(R)** Built and parsed in the vendored tree and in pi-ai (`adapter.ts:473`; `LW:vendor/deepseek/packages/llm/llm-pi-ai/src/stream.ts` maps pi-ai events to chunks and has no path for logprobs). The rules forbid editing `vendor/` to make engine code work (`LW:DEVELOPMENT.md:10`, `LW:engine/DEVELOPMENT.md`), and the vendored tree's own rules ask for full per-file coverage, snapshots and "model-visible means logged". Avoid it.
- **(R)** The single point in LittleWhale's own code is the **gateway**: a transform has `request(body, context)` and `stream(context).chunk(payload)` (`LW:engine/gateway/README.md`; `exchange.mjs:239-240, 306-318`), and `context` carries `session`, `turn`, `step` and `purpose`, which is the alignment with the transcript.
- **(R)** Two limits. Transforms run in the order of the feature registry for both directions (`LW:engine/features/index.mjs`, `compile/index.mjs:216`), so one feature cannot see both the final request (it must be last) and the untouched reply (it must be first). And the web server does not pass a `features` list to the engine (`web/server.mjs:122`), so an unregistered research feature cannot run under it. A recorder inside LittleWhale therefore means either a registered feature or a small tap in `exchange.mjs`.

### B6. The three ways compared

| | (a) LittleWhale asks and stores | (b) Recording proxy | (c) LWIE writes a file per request |
| --- | --- | --- | --- |
| Code in LittleWhale | A registered feature with an option, rule, plugin, tests per equivalence class, README, generated docs, two user-guide pages; plus `seed` in the sampling map or a tap in the gateway. Several pull requests (`LW:DEVELOPMENT.md:11`) | None | None |
| New code | About 300 to 400 lines and as many of tests (I) | Proxy 200 to 300 lines, driver 150 to 200, tests 200, no dependencies (I) | Rust in the daemon; and `seed`, reply limit and thinking still need another answer |
| Sees the exact wire | Only with the gateway tap | Yes, both directions, by construction | Yes, and the tokens themselves |
| Aligned with turn and step | Yes, from `context` | No: labels are removed before the proxy. Rebuilt from the requests themselves (below) | No |
| Testable without the Mac | Yes, scripted model | Yes: alone with Node's built-ins; with LittleWhale and the scripted model; with LWIE's daemon and its fixture module on Linux | Fixture only |
| Stage 2 | Is stage 2's first half, built early | Parser and record format move into a gateway transform; the proxy stays as a flight recorder | Nothing reusable; the API is still needed. Against LWIE's own line, "keep … prompts and generated text in their respective clients" (`LWIE:daemon/README.md:190`) |

**Recommendation: (b).** It is the least code, touches neither product's run-time path, and is the only one whose recording is complete by construction. Its one weakness, the missing turn and step, is small: each request carries its whole conversation, requests arrive one at a time (`parallel: 1`, one engine thread in LWIE), so a request's agent is known from its system prompt and tools, and its place from the request whose messages it extends. The session log gives the same steps in the same order per agent for a cross-check (I).

Where it differs from the owner's sketch: only in who reads. LWIE returns the values through its API; a proxy reads them now, LittleWhale later.

**What the proxy does**

1. Forwards every request to LWIE. On `POST …/chat/completions` it adds `logprobs: true`, `top_logprobs: 20`, `seed`, `max_tokens` when absent, and `lwie_details: true` (one chunk and token id per token, `LWIE:daemon/src/http.rs:593, 628-633`: a free cross-check that survives an aborted request).
2. Writes the body as sent and every response byte as received, before any parsing.
3. Gives LittleWhale the reply without the recorder's data: drops the chunk that carries only the records (LWIE plans one chunk before the finish chunk, several megabytes for a long reply) and removes `lwie_*` keys. LittleWhale then sees what it would see without the experiment, and the unread pi-ai parser is not put to the test.
4. Passes aborts upstream and marks the record `aborted`.
5. Has a replay mode: sends recorded requests again with `lwie_prompt_logprobs: true`, `max_tokens: 1`, and stores the read-side records beside the original.

**Record format: one folder per run**

```
<batch>/manifest.json           commits of both repositories, LWIE model list and settings, harness and
                                workflow ids, the prompt, seeds, window, proxy options, command line
<batch>/run-1/run.json          seed, start, end, outcome (answered | timeout | stalled | error), LittleWhale
                                run id, number of requests, failed checks
<batch>/run-1/requests.jsonl    one line per exchange, in arrival order (index, below)
<batch>/run-1/requests/0001/
    request.json                body exactly as sent to LWIE
    response.sse                bytes exactly as received from LWIE (response.json when not a stream)
    meta.json                   times, status, aborted, fields the proxy added, finish reason, usage, checks
    generated.jsonl             derived: one line per generated token
    prompt.jsonl                derived, from the replay: one line per read token
    replay/                     the replay's own request.json and response
<batch>/run-1/littlewhale/      copy of logs/<group>/<run id>/ and of the run's dsh/sessions folders
<batch>/run-1/environment/      the files the agents made (the game)
```

- `requests.jsonl` line: `n`, `at`, `path`, `status`, `agent` (lead, builder, checker, scout, planner or other, from the system prompt's hash), `tools` (names), `messages` (count), `extends` (the earlier request whose messages are a prefix of this one, or null), `seed`, `prompt_tokens`, `completion_tokens`, `finish_reason`.
- `generated.jsonl` line, one per token id in emission order, with LWIE's planned fields (`lwie-export-path.md` C9): `i`, `id`, `position`, `token`, `bytes`, `logprob`, `rank`, `entropy`, `margin`, `phase` (`thinking`, `text`, `tool_call`, `end`), `top` (list of `{id, token, bytes, logprob}`).
- `prompt.jsonl` line: `position`, `id`, `text`, `logprob`, `rank`, `entropy`, `margin`, and `message` (index and role in `request.json`, found by matching text; filled at analysis). **Convention to fix with LWIE and to test:** the values at position `p` describe token `p` given the tokens before it. An off-by-one here would be silent.
- Checks the recorder computes and stores, never hides: number of token records equals `usage.completion_tokens`; record ids equal the ids of the `lwie_details` chunks; the bytes of the `thinking` and `text` tokens equal the streamed text; read-side positions cover the prompt up to `usage.prompt_tokens`.

Alignment is by token index, not by text: the list covers tool-call tokens and the end token that `content` never shows (`lwie-export-path.md` C9).

**Stage 2, so the MVP does not block it.** Keep OpenAI's field names with LWIE's extras beside them; keep the parser a pure function apart from the proxy's HTTP code; keep the record format free of anything only a proxy knows. Stage 2 will also need `seed` in LittleWhale's sampling map, the records during the stream rather than at its end, and a cheaper read side in LWIE. None of that is needed now.

## 4. C. Testing without the Mac

### C7. The scripted model

- **(R)** `LW:engine/testing/scripted-model/`: `startScriptedModel({models: {<id>: {contextWindow, maxOutput, script}}, routes})`. A script is a list of steps, one per request: `say`, `call`, `calls`, `callRaw`, `fail`, `overflow`, `hang`, `disconnect`, `empty`, a function, and `raw(payloads, {delayMs})` (`steps.mjs:87-90`): "each payload as a `data:` line: an object as JSON, a string as it is. Nothing is added, not even `[DONE]`".
- **(R)** Its normal chunks carry no logprobs (`wire.mjs`), but **`raw` can emit the planned fields exactly**: per-token chunks with `lwie_token_id`, the records chunk, the finish chunk, a usage chunk, `"[DONE]"`. It records every request body it receives (`server.mjs:204`), so a test can assert that the added fields arrived.
- Tests this allows: proxy alone (client → proxy → scripted model: added fields, bytes on disk equal bytes sent, the client's stream free of recorder data, derived files, checks, abort, a multi-megabyte chunk, a non-stream reply); and the chain (LittleWhale → proxy → scripted model) through the engine test harness, whose spec already takes a `providerURL` for "a proxy in front of" the scripted model (`LW:engine/testing/README.md:71`), or through the web server as `run.e2e.mjs` does.
- Limit: the chain tests need Node 24 and `npm run setup`, which this container does not have and which I was not to install. The proxy-alone tests run on Node 22 with built-ins.

### C8. A live rehearsal on Linux (assessment on paper)

- **What it takes (I).** Node 24, pnpm and `npm run setup`; llama.cpp's server and a small model file of 1 to 3 GB (network for both); `bwrap` for the Builder's `bash`, which a container often lacks, in which case every `bash` call is refused (`LW:web/DEVELOPMENT.md:44`); Chromium for the Checker. On 4 CPUs a small model reads a 5,000-token prompt in minutes and writes a few tokens per second, so use a trivial request ("write hello.html"), not Pong.
- **What it would show.** LittleWhale working through the proxy against a real server (stream, keep-alives, aborts), the driver's loop from launch to collection, generated-side records and their checks against a real tokenizer, the seed reaching the server.
- **What it would not show.** LWIE's extra fields and the read side (llama.cpp and Ollama return generated-token logprobs only (I)); LWIE's template rules, thinking shape and whole-call stream; OmniCoder's behaviour; memory and time on the Mac; the macOS sandbox.
- **Assessment.** Optional. Two cheaper rehearsals cover more of what is specific here: the chain on the scripted model (shows what LittleWhale really sends), and **LWIE's own daemon on Linux with its fixture module** (`LWIE:scripts/fixture/`, used by `scripts/service_test.py`; `cargo` is present in this container), which serves the real HTTP shapes if the LWIE change gives the fixture synthetic records, as its plan says (D12, "HTTP shape").

## 5. D. Launch and rules

### D9. The one command for the Mac

Steps, with the uncertain ones marked.

1. **Checks before anything is loaded:** Node version, `vendor/deepseek` built, Chrome present, LWIE built, model file present, ports free. Fail here, not an hour in.
2. **LWIE:** `./lwie -m omnicoder -c 32768`, then wait for `GET http://127.0.0.1:8080/v1/models` to list `omnicoder-9b` with `context_length: 32768`. **(U)** whether this command returns or opens a terminal chat, and how to start the daemon and load without a terminal: for the LWIE side to say.
3. **Probe:** one small direct request to LWIE with `logprobs: true`. Stop if it answers 400.
4. **Proxy:** started with LWIE's address, its own port and the batch folder.
5. **LittleWhale:** `LITTLEWHALE_HOME=<batch>/home PORT=<port> node web/server.mjs`. A new home, so the owner's own profile is not touched.
6. **Set up over HTTP:** the provider (the proxy's address, `api: "openai"`); `GET /api/models` to check the window arrived; if mismatch 4 is fixed on this side, `POST /api/harnesses` with a copy of Mini Coder plus the four `thoughtOpenedByTemplate` values and `POST /api/workflows` pointing at it (`LW:web/README.md:223, 615`).
7. **Three times, one after another:** tell the proxy the run folder and seed; `POST /api/runs` with the workflow, a new environment name and the model; `POST /api/runs/<id>/messages` with the Pong request; poll until the turn is back at `user` with a last message from `coder`, or an error message, or the time limit, or a stall (no new request for N minutes, or the same request repeated); `POST /api/runs/<id>/stop`; copy logs, sessions and environment; write `run.json`.
8. **Replay** the recorded requests for the read side (can also run later, alone).
9. **Shut down** LittleWhale and the proxy on every exit path; write the manifest; print the folder.

Uncertain: step 2; LWIE's fields (not built yet); mismatches 4 to 7; whether an approval request can appear (none expected with permission mode off (I); if one does, record it and end the run as blocked); the macOS sandbox on a first run; Scout's web tools without a search provider; duration. From LWIE's inferred figures, generation with records runs at 25 to 27 tokens per second and the replay at 35 to 40 ms per prompt token, so a run may take an hour or more and its replay from half an hour (last request of each conversation only) to several hours (every request). A dry mode that runs steps 4 to 9 against the scripted model should exist, to rehearse here and once on the Mac without loading the model.

### D10. Standing rules that apply

- **(R)** The recommended route changes no product code, so the feature rules do not apply: no option, no equivalence-class end-to-end tests, no generated docs, no user-guide page (nothing a user sees or does changes; `LW:AGENTS.md`, `LW:docs/DEVELOPMENT.md`).
- **(R)** Whatever is committed to LittleWhale still needs: an entry in the development log, `.agents/notes/YYYY-MM-DD-topic.md`, in the same commit; a README for the new folder linked from the README above it and a `DEVELOPMENT.md` beside it; tests written first; English only; one change per pull request, and "a change that grows past a few files of code is two changes" (`LW:DEVELOPMENT.md:11`), so proxy and driver are two; the commit authored by the person, with the agent's trailer. No backward compatibility: the record format may change freely, with no reader for an older one.
- **(I)** Place: a root-level folder on the experiment's branch, for example `experiments/perplexity-signal/`. LittleWhale is the natural home because the tests reuse its scripted model. The maintainer decides; the branch need not merge for the MVP to run.
- **(R)** The harness copy of step 6 is made at run time in a throwaway home. It is not a change to a predefined harness, so the maxims and the user guide are not involved. Changing the shipped Mini Coder instead would involve both (`LW:docs/maxims.md`, read first).
- **(R)** Were the recorder built inside LittleWhale later: a feature folder under `engine/features/`, a toggle that is off in every preset, the steps of "Adding a feature" (`LW:engine/DEVELOPMENT.md:54-67`: rule test-first, plugin, one end-to-end test or more per class, README, `npm run docs`, the group table of `docs/harnesses.md`), registration in `features/index.mjs` by the architect, records under `plugin:littlewhale/…`, and `docs/data.md` for any file it writes. Never an edit in `vendor/`.

## 6. What can be tested here, and what needs the Mac

| Here | Needs |
| --- | --- |
| Proxy alone: added fields, raw capture, stripped reply, parser, checks, abort, large chunk, replay mode | Node 22, nothing else |
| LittleWhale → proxy → scripted model: what LittleWhale really sends (settles the (U) rows of A3), that Mini Coder runs unchanged through the proxy, the harness copy for mismatch 4 with a scripted `…</think>answer` reply, the driver and the dry mode | Node 24 and `npm run setup` (network) |
| Proxy → LWIE daemon with the fixture module: the real HTTP shapes | The LWIE branch, `cargo` |

Only the Mac can show: real values and their correctness (LWIE's own tests); the Qwen3.5 template accepting LittleWhale's messages (mismatch 6); OmniCoder actually working as Mini Coder with these settings; memory and time at 32,768; the three runs.

## 7. Open risks and unknowns

1. **The unread pi-ai body** (rows marked U in A3). Cheap to settle: one chain test on the scripted model.
2. **Mismatches 2 to 5 are silent.** Without the fixes the runs complete and look plausible, and the data is about a truncated, same-seeded agent that reads its own thoughts as answers.
3. **Records at the end of the stream are lost when a request is aborted or fails** (LWIE's planned delivery). Token ids survive through `lwie_details`. Count the affected requests in `run.json`.
4. **Replay faithfulness.** The replayed prompt is token-identical only if LWIE renders the same body the same way, which it should (I). The fast choice, replaying only the last request of each conversation, assumes earlier requests are token prefixes of it; the template keeps reasoning only after the last user query (`LWIE:modules/apple-m5-pro/qwen3.5/plugin/README.md:9`), so a user-role message mid-conversation (a nudge, for example) breaks that. Replaying every request is always right and costs hours.
5. **Generation with records leaves LWIE's fast path** (no drafting; `lwie-export-path.md` risk 3). If that changes the reply, the recorded runs are not the runs a normal user gets. It is LWIE's to prove.
6. **Runs are not independent at the rounding level:** LWIE reuses the prompt of the previous request, and the lead's first request is the same in all three runs. Ejecting and loading between runs removes the doubt at the cost of load time (I).
7. **An endless run.** Unlimited retries and one-hour timeouts mean a run can circle for a long time. The driver's time limit and stall check are part of the MVP, not polish.
8. **The Checker may find nothing to check** if Chrome or the sandbox fails on the Mac; the run still completes and is recorded, but shorter.
9. **Three runs of one task show whether anything is visible, nothing more.** The format keeps every raw byte so a later, larger batch needs no change.

## 8. Verified and inferred

- **Read in the code or its documentation:** everything marked (R); all `path:line` references were opened, and the line numbers re-checked at the end.
- **Run:** only `unslothFamily(...)` on model ids, and a character count of the prompt and tool files.
- **Inferred:** token counts and the window proposal; line counts of new code; that all model traffic of a run goes to the one provider; that no approval appears; the Linux rehearsal; durations, which rest on the LWIE investigator's own inferred figures.
- **Not verified:** anything pi-ai writes or tolerates; LWIE's planned fields, which do not exist yet; LittleWhale's tests, none of which could be run here.
