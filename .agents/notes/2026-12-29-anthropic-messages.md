# Serve the Anthropic format

Issue [#158](https://github.com/ddonofrio/lwie/issues/158).

## Problem

Clients that speak only the Anthropic format, such as Claude Code, got HTTP 404.

## Change

- `daemon/src/messages.rs` turns a Messages request into a chat request and the reply into content blocks or typed events. From there on it takes the path of the chat route, so the module and the engine do the same work as before.
- `POST /v1/messages/count_tokens` counts beside a generation. The module interface has two new operations, `counter` and `count`, on a handle of their own that holds only a tokenizer. `lwie::Counter` owns that handle and can go to another thread. The daemon opens it at the first count and drops it with the model.
- The worker reports which stop string ended a reply, and the key can come as `x-api-key`.

## Decisions

- Without `thinking` the model does not reason, as in Splash and in the Anthropic service.
- Forced tools and JSON formats are translated and refused by the chat route, so they start to work when that route can hold a grammar ([#157](https://github.com/ddonofrio/lwie/issues/157)).
- The accounting line of Claude Code is left out of the prompt. It is no instruction and stands first, so where it changes between requests it would undo the reuse of prefixes.
- A message with the role `system` is refused. Claude Code 2.1.358 sends one at first, together with tools that it declares only in part, and falls back to complete ones after the refusal.

## Validation

Tests of the boundary, the SDK, the Qwen4 plugin and the service, and the Anthropic Python client against the fixture, whole and as a stream, with tools and thinking. Claude Code 2.1.358 worked against the fixture through its fallback, without a real model. On the Mac mini with M5 Pro, Claude Code 2.1.358 with Qwen4 answered a greeting, and read one file and wrote another with its own tools, without an HTTP error. Each later turn reused the start of the prompt.
