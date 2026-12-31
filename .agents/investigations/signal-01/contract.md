# Wire contract for token-level uncertainty (MVP)

The one description of what LWIE accepts and returns, and of what the recorder stores. LWIE's side, the recorder and the analysis are written against this file. Change it here first.

All log-probabilities are natural logarithms of the model's RAW distribution over the whole vocabulary: the scores before the grammar mask, the penalties, top-k, top-p, min-p and the temperature. Entropy is in nats over the whole vocabulary. Rank is 1 for the favourite token; ties are ordered by score descending, then by smaller token ID. Margin is the log-probability of the first token minus that of the second, never negative.

## 1. Request

Only `POST /v1/chat/completions`. Every other route keeps refusing `logprobs` as today and refuses `lwie_prompt_logprobs` the same way.

| Field | Type | Meaning |
| --- | --- | --- |
| `logprobs` | boolean | `true` asks for one record per GENERATED token. `false`, `null` or absent: as today |
| `top_logprobs` | integer 0 to 20 | Alternatives listed per generated token. Valid only with `logprobs: true`. Default 0 |
| `lwie_prompt_logprobs` | boolean | `true` asks for one record per READ token of the prompt |

- A request with neither field set to `true` must produce exactly the engine request and the HTTP reply it produces today.
- If the loaded module does not advertise the feature `token-scores`, an asking request is refused with HTTP 400 and a message that names the feature.
- The daemon passes the three fields to the module at the top level of the engine request, under the same names, not inside `overrides`.

## 2. What the module returns

In its final result, beside what it returns today:

```json
{
  "logprobs": [
    {"id": 1234, "position": 5012, "bytes": [72, 105], "logprob": -0.21, "rank": 1,
     "entropy": 0.83, "margin": 1.9, "phase": "text",
     "top": [{"id": 1234, "bytes": [72, 105], "logprob": -0.21}, {"id": 99, "bytes": [72], "logprob": -2.11}]}
  ],
  "prompt_logprobs": {
    "first_position": 1,
    "ids": [..], "bytes": [[..], ..], "logprob": [..], "rank": [..], "entropy": [..], "margin": [..]
  },
  "sampling": {"temperature": 0.6, "top_k": 20, "top_p": 0.95, "min_p": 0.0, "seed": 3, "rule": false}
}
```

- `logprobs`: one record per generated token ID, in emission order. It covers EVERY generated token: thinking, visible text, the text of tool calls, and the end token. `position` is the token's absolute position in the sequence (the prompt's first token is 0). `phase` is `thinking`, `text`, `tool_call` or `end`. `top` holds `top_logprobs` entries in descending order and is absent when that is 0. Present only when the request set `logprobs: true`.
- `prompt_logprobs`: columns of equal length. Entry `i` describes the token at position `first_position + i` GIVEN the tokens before it: its ID, its bytes, the log-probability the model gave it, its rank, and the entropy and margin of the distribution it was drawn against. Position 0 has no record, so `first_position` is 1. Present only when the request set `lwie_prompt_logprobs: true`.
- `sampling`: every generation setting in force for this reply, as the SDK resolved it (the temperature, `top_k`, `top_p`, `min_p`, the penalties, the seed, `max_tokens`, `enable_thinking`), and in `rule` whether a declared-output rule constrained it. Present when either field was asked. The example above shows only some of the settings.

## 3. What the daemon returns

Non-streamed reply:

- `choices[0].logprobs` is `{"content": [item, ..]}` instead of `null`. Each item carries OpenAI's fields `token` (the bytes as text, lossy), `bytes`, `logprob`, `top_logprobs` (a list of `{token, bytes, logprob, lwie_id}`), and LWIE's extras `lwie_id`, `lwie_position`, `lwie_rank`, `lwie_entropy`, `lwie_margin`, `lwie_phase`.
- A top-level `lwie_prompt_logprobs` holds the module's columns, with a `text` column added (each token's bytes as text, lossy).
- A top-level `lwie_sampling` holds the module's `sampling`.

Streamed reply: exactly one extra chunk, sent before the finish chunk. Its `choices[0].delta` is `{}`, its `choices[0].logprobs` is the object above, and it carries `lwie_prompt_logprobs` and `lwie_sampling` at the top level. Every other chunk keeps `"logprobs": null`.

- A tool call that the daemon could not read comes back to the client as text in `content`. Its tokens keep the phase `tool_call`, so the text of the `thinking` and `text` tokens then lacks it.

Differences from OpenAI, to be stated in the daemon's README: the list covers tokens that `content` does not show (tool-call text, the end token), so it is aligned by token index and not by text; and a stream delivers the records once, at the end.

## 4. What the recorder stores

One folder per run, as `littlewhale-recording-path.md` section B6 gives it. In short:

```
<batch>/manifest.json
<batch>/run-N/run.json
<batch>/run-N/requests.jsonl
<batch>/run-N/requests/0001/request.json     body exactly as sent to LWIE
<batch>/run-N/requests/0001/response.sse     bytes exactly as received (response.json when not a stream)
<batch>/run-N/requests/0001/meta.json
<batch>/run-N/requests/0001/generated.jsonl  derived: one line per generated token
<batch>/run-N/requests/0001/prompt.jsonl     derived, from the replay: one line per read token
<batch>/run-N/requests/0001/replay/
<batch>/run-N/littlewhale/
<batch>/run-N/environment/
```

- `generated.jsonl` line: `i` (index in the reply, from 0), `id`, `position`, `token`, `bytes`, `logprob`, `rank`, `entropy`, `margin`, `phase`, `top` (list of `{id, token, bytes, logprob}`).
- `prompt.jsonl` line: `position`, `id`, `text`, `bytes`, `logprob`, `rank`, `entropy`, `margin`.
- The recorder adds to each chat request, and writes down in `meta.json` that it did: `logprobs: true`, `top_logprobs: 20`, `seed` (run seed × 100,000 + the request's number in the run), `max_tokens` when the request has none, `lwie_details: true`. It hands the client the reply without the records chunk and without any `lwie_` key.
- Replay: the recorded request sent again with `lwie_prompt_logprobs: true`, `logprobs: false` and `max_tokens: 1`.
