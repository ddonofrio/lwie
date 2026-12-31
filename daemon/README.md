# Serve a local model

`lwied` owns the loaded model and serves HTTP on `http://127.0.0.1:8080/v1` by default. Local applications manage the service through the [control client](../control/README.md). To embed inference in your own process, use the [Rust SDK](../sdk/README.md). For service changes, see [development](DEVELOPMENT.md). `lwied` takes no arguments except `--help` and `--version`.

## Connect an application

Use the [CLI](../cli/README.md) to start the service and load a [supported model](../profiles/README.md). Use the base URL printed at startup and the ID returned by the models endpoint. For example, with the default local policy and OmniCoder loaded, run

```sh
curl -s http://127.0.0.1:8080/v1/models
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"omnicoder-9b","messages":[{"role":"user","content":"Name a moon of Jupiter."}],"stream":true,"enable_thinking":false}'
```

An application using the OpenAI Python client can direct requests to LWIE.

```python
import os
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1",
                api_key=os.getenv("LWIE_API_KEY", "local"))
model = client.models.list().data[0].id
reply = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "What is 4 + 5?"}],
    extra_body={"enable_thinking": False},
)
print(reply.choices[0].message.content)
```

## HTTP scope

| Endpoint | Behavior |
| --- | --- |
| `GET /health` | Process health |
| `GET /v1/models` | List the currently served model, or an empty list |
| `GET /v1/models/{id}` | Retrieve one served model |
| `POST /v1/chat/completions` | One assistant reply or tool calls for a text conversation |
| `POST /v1/responses` | One stateless text response, function calls or a sequence of typed events |
| `POST /v1/messages` | One reply, tool uses or a stream of events in the [Anthropic format](#anthropic-messages) |
| `POST /v1/messages/count_tokens` | The tokens of the prompt that the same request would read |
| `POST /v1/completions` | Continue a string or an array of token IDs |
| `POST /v1/embeddings` | One unit vector per input from the resident model, when [embeddings](#embeddings) are enabled |

The [models](https://developers.openai.com/api/reference/resources/models/methods/list/) and [chat completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/) routes implement a text subset of the OpenAI interface. The completions routes support a JSON response and server-sent events with `stream: true`. Select `stream_options.include_usage` for usage before `[DONE]`. `usage.prompt_tokens_details.cached_tokens` counts the prompt tokens that the module [reused from the previous request](../modules/apple-m5-pro/qwen3.5/plugin/README.md#shared-prompt-prefixes). Send the full [message history](../modules/apple-m5-pro/qwen3.5/plugin/README.md) per request. Use a single choice and up to four stop strings of up to 65,536 bytes. Send plain text or text content parts. A request without `model` uses the resident one. The request size limit is 8 MiB.

Use `max_completion_tokens`, which wins, or `max_tokens`, `temperature`, `top_p`, `seed`, `presence_penalty` and `frequency_penalty`. LWIE also accepts `top_k`, `min_p`, `repeat_penalty` (also as `repetition_penalty`), `penalty_last_n` and `enable_thinking`. `seed: -1` draws a new seed. `top_k` goes from 1 to 128, and with [Qwen4](../modules/apple-m5-pro/qwen4/plugin/README.md) it has no limit: 0 and -1 mean the whole vocabulary. The penalties of Qwen4 count the whole text and have no `penalty_last_n`. A value applies for one request. `reasoning_effort` and `preserve_thinking`, also inside `chat_template_kwargs`, reach a module whose conversation format has them, such as [Qwen4](../modules/apple-m5-pro/qwen4/plugin/README.md). `/v1/responses` takes the effort from `reasoning.effort`. `lwie_details: true` adds token IDs and server timings for comparisons. Client measurements include transport and parsing.

### Context window

Each model entry reports the context capacity in tokens, as `context_length` and `max_model_len`. It is what the loaded model holds, which can be a few tokens less than the `context` setting: Qwen4 holds 131,056 with a setting of 131,072. Both fields hold the same value. Clients can use either name to size a conversation. The prompt and the generated tokens share this capacity. An output limit larger than the remaining space ends at the context, and the reply finishes with `length`. A prompt longer than the context returns HTTP 400 with the code `context_length_exceeded`, which lets an application shorten the conversation and retry. Select the capacity with the `context` [load setting](../sdk/README.md); a new value takes effect on the next load.

```json
{"id":"omnicoder-9b","object":"model","created":0,"owned_by":"local","context_length":102400,"max_model_len":102400}
```

### Tool calls

Declare function tools with `tools` in the [chat completions format](https://developers.openai.com/api/docs/guides/function-calling). The model decides when to call them. Use `tool_choice` `auto` or omit it; `none` hides the tools for that request. `required` or a named function makes the reply [a call](#declared-output). A reply with calls has `finish_reason: "tool_calls"`, `message.tool_calls` with JSON string arguments and any text the model wrote before the first call as `content`. Streaming sends that text as it is generated and then one `tool_calls` delta per call. Set `parallel_tool_calls: false` to keep only the first call.

Return each result as a `tool` message after the assistant message that carries its `tool_calls`, then send the conversation again. A call of the history whose arguments are no JSON object, as an output limit can leave one, goes to the module as it is: Qwen4 shows it to the model as incomplete, and Qwen3.5 refuses it. The module never reads calls inside that reasoning. If the output ends inside an incomplete call, the reply returns that markup as text, up to a stop string if it has one.

```python
tools = [{"type": "function", "function": {
    "name": "read_file", "description": "Read a file.",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}},
                   "required": ["path"]}}}]
messages = [{"role": "user", "content": "Summarize README.md."}]
reply = client.chat.completions.create(model=model, messages=messages, tools=tools)
message = reply.choices[0].message
messages.append(message)
for call in message.tool_calls or []:
    path = json.loads(call.function.arguments)["path"]
    messages.append({"role": "tool", "tool_call_id": call.id, "content": open(path).read()})
reply = client.chat.completions.create(model=model, messages=messages, tools=tools)
```

The Responses route accepts `function` tools, `function_call` and `function_call_output` input items and returns `function_call` output items. In a stream each call produces `response.function_call_arguments.delta` and `response.function_call_arguments.done`. Input `reasoning` items are ignored.

### Token scores

`/v1/chat/completions` can return how sure the model was of each token. That needs a module with the feature `token-scores`; with another one the request returns HTTP 400. The [Qwen3.5 module](../modules/apple-m5-pro/qwen3.5/plugin/README.md#token-scores) lists it and the Qwen4 module lacks it. The code that reads the scores on the device has not run on a Mac yet. An asking request is slow, because it writes without drafts. A request that does not ask is served as before.

| Field | Value | Asks for |
| --- | --- | --- |
| `logprobs` | `true` | A record per generated token |
| `top_logprobs` | 0 to 20, with `logprobs: true` | That many of the best tokens in each of these records |
| `lwie_prompt_logprobs` | `true` | A record per token of the prompt after the first |

All values describe the raw distribution of the model over its whole vocabulary: before a declared output, the penalties, `top_k`, `top_p`, `min_p` and the temperature. Log-probabilities are natural logarithms.

| Value | Meaning |
| --- | --- |
| `logprob` | The log-probability of the token |
| `lwie_rank` | Its place among all tokens, 1 for the favourite. Of two equal ones the smaller ID comes first |
| `lwie_entropy` | The entropy of the distribution in nats |
| `lwie_margin` | The log-probability of the first token minus that of the second, never negative |
| `lwie_position` | The place of the token in the sequence, where the first token of the prompt is 0 |
| `lwie_phase` | `thinking`, `text`, `tool_call` or `end` |
| `lwie_id` | The token ID |

`choices[0].logprobs.content` lists the generated tokens. Each item has `token`, `bytes`, `logprob` and `top_logprobs`, as OpenAI names them, and the values above. A token can hold a part of a character: `bytes` is exact, and `token` shows such a part as `�`. `lwie_prompt_logprobs` holds the columns `ids`, `text`, `bytes`, `logprob`, `rank`, `entropy` and `margin`. Entry `i` is the token at position `first_position + i`, judged by the tokens before it. `lwie_sampling` has every generation setting of the reply, such as its `temperature`, `top_k`, `top_p`, `min_p`, penalties, `seed` and `max_tokens`, and in `rule` whether a [declared output](#declared-output) held it.

Two things differ from OpenAI:

- The list covers every generated token, also those that `content` does not show: the text of tool calls and the end token. Align it by token, not by text.
- A stream delivers all records once, at its end, in a chunk with an empty `delta` just before the one with `finish_reason`. Every other chunk has `"logprobs": null`.

`/v1/completions` and `/v1/responses` refuse `logprobs: true` and `lwie_prompt_logprobs: true`. `/v1/messages` ignores both, like every field that it does not know.

### Declared output

LWIE [holds the reply](../modules/grammar/README.md) to what a request declares, token by token, while the model writes it.

| Request | Reply |
| --- | --- |
| `response_format: {"type": "json_object"}` | One JSON object |
| `response_format: {"type": "json_schema", ...}` | JSON that follows the schema |
| `tool_choice: "required"` | One or more calls of the declared functions |
| `tool_choice: {"type": "function", "function": {"name": ...}}` | One call of that function |
| `strict: true` in a function | Calls whose arguments follow its parameters |

```python
schema = {"type": "object", "properties": {"city": {"type": "string"}, "people": {"type": "integer"}},
          "required": ["city", "people"], "additionalProperties": False}
reply = client.chat.completions.create(
    model=model, messages=[{"role": "user", "content": "Which city is the largest in Japan?"}],
    response_format={"type": "json_schema", "json_schema": {"name": "city", "strict": True, "schema": schema}},
)
print(json.loads(reply.choices[0].message.content))
```

A model that reasons does so freely, and the answer after that follows the format. With Qwen3.5 the reasoning stays in `content` before `</think>`, so send `enable_thinking: false` or read the text after that mark. `/v1/responses` takes the format in `text.format`, and `/v1/messages` in `output_config.format`. `/v1/completions` takes none. With `strict: true` a schema with a keyword that LWIE cannot hold returns HTTP 400 and its name. Without it that keyword is ignored. An output limit can end the JSON early, and the reply then finishes with `length`. Say in the prompt what the JSON is for, because the model does not see the schema of a format. The first request of this kind after a load reads the vocabulary once more, which stays in memory until the model goes.

### Reasoning

A model that reasons does so before its answer. With Qwen4 a chat gives the two apart, `reasoning_content` beside `content`, both in a message and in the changes of a stream, and `/v1/responses` returns an item of type `reasoning` before the message. `usage` counts the reasoning tokens. Send `reasoning_content` back with the history. Stop strings are also found in the reasoning. With the Qwen3.5 module both parts stay in `content`, with `</think>` between them, and so they do in the SDK. The local `chat` operation, which the [terminal console](../cli/README.md#load-chat-and-release) uses, gives them apart as `reasoning` and `text`.

### Long prompts

A stream answers within two seconds, also while the engine still reads the prompt or other requests are ahead. After that it sends a change without text every two seconds of silence. A failure that comes later arrives as an `error` event before `[DONE]`.

### Text Responses

Send a string or message list as `input`. Use `instructions` for a leading instruction, `max_output_tokens` for an output budget and `store=False` for stateless execution. Include previous turns in each new request. For [typed streaming](https://developers.openai.com/api/docs/guides/streaming-responses), collect `response.output_text.delta` and check for the final `response.completed` event. A length limit produces `response.incomplete`.

```python
response = client.responses.create(
    model=model, input="Name a moon of Jupiter.", store=False,
    extra_body={"enable_thinking": False},
)
print(response.output_text)
```

This interface supports synchronous text requests. Use the local control client for model administration and application storage for conversation history. See the [client interoperability test](../scripts/openai_client.py).

### Anthropic Messages

`POST /v1/messages` serves clients that speak the [Anthropic format](https://platform.claude.com/docs/en/api/messages), such as Claude Code or the Anthropic Python client. Their base URL has no `/v1`.

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local
export ANTHROPIC_MODEL=qwen4-35b-a3b ANTHROPIC_DEFAULT_HAIKU_MODEL=qwen4-35b-a3b
claude
```

- `max_tokens` and `messages` are required, and the last message is one of the user. `model` names the resident model or is absent.
- `system`, text, `thinking`, `tool_use` and `tool_result` blocks, custom `tools`, up to four `stop_sequences`, `temperature`, `top_p`, `top_k` and `stream` work. Images, documents and the tools that Anthropic runs return HTTP 400.
- The model reasons only if `thinking` is `enabled` or `adaptive`. `output_config.effort` is the `reasoning_effort` of the chat route. `budget_tokens` is ignored.
- `tool_choice` is `auto`, `none`, `any` or `tool`. The last two and `output_config.format` [hold the reply](#declared-output). `disable_parallel_tool_use` keeps only the first use.
- `usage.input_tokens` leaves out the tokens reused from the previous request, which are in `cache_read_input_tokens`. In a stream both come with the last `message_delta`. `cache_control` is ignored: the reuse is automatic.
- The line `x-anthropic-billing-header:` that Claude Code puts before its instructions is left out of the prompt. It is no instruction, and where it changes between requests no prompt could reuse the start of the last one.
- Messages have the role `user` or `assistant`. Another one returns HTTP 400. Claude Code tries `system` at the start of a session, and sends its request again without it.
- An image in a tool result is refused too, also when it comes back with the history.
- The model does not see `is_error`, so the text of a tool result has to say what failed. The `signature` of a thinking block has no meaning here. Other fields are ignored.

`POST /v1/messages/count_tokens` runs beside a generation and does not wait in the queue. The first count after a load reads the tokenizer again, which stays in memory until the model goes.

A failure has the status of the [table below](#lifetime-and-capacity) in the form `{"type":"error","error":{"type":…,"message":…}}`. A prompt that exceeds the context says `prompt is too long`, the words by which clients shorten a conversation. See the [client interoperability test](../scripts/anthropic_client.py).

### Embeddings

The daemon opens a second listener, `http://127.0.0.1:8081/v1` by default, and serves `POST /v1/embeddings` on both addresses. The embeddings address also serves `/health` and the model routes, and lists a model only if its module provides embeddings. Both services use the one resident model. Set `embeddings.enabled` to false in the [local policy](#local-policy) and restart the daemon to turn them off. `lwie status` prints the embeddings address, and the control status reports it under `embeddings.base_url`.

```sh
curl -s http://127.0.0.1:8081/v1/embeddings \
  -H 'Content-Type: application/json' \
  -d '{"model":"omnicoder-9b","input":["first text","second text"]}'
```

The route follows the [OpenAI embeddings interface](https://developers.openai.com/api/reference/resources/embeddings/methods/create). Send `input` as a string, a list of up to 2,048 strings, a list of token IDs or a list of token ID lists. Each input returns one vector scaled to unit Euclidean length. Use `encoding_format` `float` or `base64`; base64 carries little-endian 32-bit values, the form the OpenAI clients request by default. `dimensions` accepts the model's own vector size. `usage` reports the input tokens. An input longer than the context returns HTTP 400 with the code `context_length_exceeded`.

Embeddings need a module that provides them. With another module the route returns HTTP 400 and the embeddings address lists no model. The [Qwen3.5 module](../modules/apple-m5-pro/qwen3.5/plugin/README.md#embeddings) provides 4,096 dimensions. The [embeddings decision](../docs/architecture/embeddings.md#results) has its measurements. Embedding requests share the inference permission and the request queue with generation, so a request waits for the generation ahead of it and receives HTTP 429 when the queue is full. If the embeddings address is unavailable at startup, the daemon keeps serving generation, reports the reason under `embeddings.error` in the status and serves the route on the main address.

## Local policy

The daemon reads `~/.lwie/config.json` at startup. Set `LWIE_HOME` to select a different private directory. The default configuration is

```json
{
  "listen": "127.0.0.1:8080",
  "embeddings": {
    "enabled": true,
    "listen": "127.0.0.1:8081"
  },
  "fan": {
    "hold": true
  },
  "log": "info",
  "auth": {
    "enabled": false,
    "models": true,
    "inference": true,
    "management": true
  }
}
```

Use loopback addresses, and a separate port for embeddings. A port of zero selects an available port. Use `error`, `warn`, `info`, `debug` or `trace` for logging. Normal logs show lifecycle and timings. Debug also shows control operation names. Keep credentials, prompts and generated text in their respective clients.

`fan.hold` asks for the fan at its maximum while the model works. It needs [the fan helper](../fan/README.md), which is installed apart. Without the helper the fan stays automatic, and the status says so under `fan`.

**Local requests are open by default.** To require a key, supply `LWIE_API_KEY` at startup or create `api.key` with mode `600` in the service directory. Set `auth.enabled` to true. For a public catalog with protected inference, set `auth.models` to false and `auth.inference` to true. Send `Authorization: Bearer <key>` or `x-api-key: <key>` for protected HTTP operations. A client library that requires a key argument can use `local` when authentication is disabled.

The private control socket checks the local user identity. The `management` flag additionally protects load, settings, eject and stop commands. Local configuration administration uses the owner's socket permission. The [SDK control client](../control/README.md) can read, apply and save an updated policy. Reload reads saved policy and credentials. Restart to change a listening address or the embeddings switch.

## Lifetime and capacity

One worker owns one resident model. The daemon accepts up to 32 queued jobs in order. A full queue returns HTTP 429. Generation returns a stream of valid UTF-8 fragments. A disconnected consumer cancels at a token boundary, and so does a client that falls 256 tokens behind. Every connected client learns how its reply ended: the queued tokens arrive first, followed by the end of the reply or its error.

A failure has the same status, type and code on every route but the [Anthropic ones](#anthropic-messages), which share the status:

| Failure | HTTP status | `type` | `code` |
| --- | --- | --- | --- |
| The model or its module refuses the request | 400 | `invalid_request_error` | `invalid_request` |
| The prompt is longer than the context | 400 | `invalid_request_error` | `context_length_exceeded` |
| The request queue is full | 429 | `rate_limit_error` | `queue_full` |
| The daemon is stopping, or the model was replaced while the request waited | 503 | `server_error` | `unavailable` |
| The client fell behind | 500 | `server_error` | `cancelled` |
| The module, the device or the system fails, and any other failure | 500 | `server_error` | `server_error` |

A stream that has already sent its status reports the same `code` in its last event.

Each request starts a fresh generation from the supplied input. The client sends the conversation history it wants the model to use. The [terminal console](../cli/README.md#load-chat-and-release) keeps its own history between messages.

Settings changed with `set` belong to the resident model. All clients share those values on subsequent requests. A request override applies only to that request and expires at completion. The next request uses the shared values again. `reset` restores the settings from the original load, including explicit launch options. Use `clear` in the console to start a new conversation with the current settings.

Eject releases the model and its shared settings while keeping the listener running. Stopping the daemon releases both.

Use [module discovery](../control/README.md#discover-new-modules) to make a newly installed module available to the running service.
