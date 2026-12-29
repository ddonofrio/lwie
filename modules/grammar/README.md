# Declared output

This crate holds a reply to what its request declares: a JSON format, or calls of its functions. It reads JSON and tokens, runs on every machine and knows no engine. The modules of [Qwen4](../apple-m5-pro/qwen4/plugin/README.md) and [Qwen3.5](../apple-m5-pro/qwen3.5/plugin/README.md) use it.

| Part | What it does |
| --- | --- |
| [`Outline`](src/outline.rs) | Reads `response_format`, `tools`, `tool_choice` and `parallel_tool_calls`, and writes a grammar for them |
| [`Vocabulary`](src/rule.rs) | Holds the tokens of a model. It is made once, at the first request that needs it |
| [`Rule`](src/rule.rs) | Says which tokens can follow any beginning of a reply, a bit for each token |
| [`calls`](src/calls.rs) | Reads the calls that the model writes |

[llguidance](https://github.com/guidance-ai/llguidance) compiles the grammar and computes the bits. It and its two libraries, toktrie and derivre, have the MIT license.

## What is held

- **The reasoning is free.** It ends at `</think>` as always. Until then the rule refuses the tokens that end a reply, so an answer has to come.
- **`json_object` and `json_schema`.** The whole answer after the reasoning is one JSON value.
- **`tool_choice: required`** makes the reply one or more calls of the declared functions. A named function, or `parallel_tool_calls: false`, makes it one call.
- **`strict: true`** in a function with `tool_choice: auto` leaves the model free to call or not, and holds each call that it starts. Without `strict` such a request has no rule.
- **An output limit** can still end a reply before it is complete. The finish reason is then `length`.

A rule costs nothing to a request that declares nothing: the engine then takes the path that it took before.

## Schemas

A JSON answer takes the keywords that [llguidance supports](https://github.com/guidance-ai/llguidance/blob/main/docs/json_schema.md). With `strict: true` another keyword is an error of the request, which names it. Without it the rule leaves that keyword out, so the answer can break it. If the library cannot read one of the patterns, it leaves out all of those that are not strict, and the length limits of their string parameters.

The model writes the arguments of a call as `<parameter=name>` blocks. A parameter of the type string is raw text between two line breaks, and any other is JSON. [`calls`](src/calls.rs) turns both into the object that the client receives. For strings the rule holds `enum`, `const`, `pattern`, `minLength` and `maxLength`. A strict function with another keyword on a string, or on its parameters as a whole, is an error.

- Parameters come in the order of the schema.
- A strict function needs a type for each limited parameter, and `properties` for each required one. Beside `enum`, `const`, `anyOf` or `oneOf` in a string parameter it can have no other limit.
- `\d` and `\w` in the pattern of a string parameter are ASCII, as in JavaScript.
- A function without `properties` takes any parameters, unless `additionalProperties` is false.
- Local references (`#/$defs/...`) work. Remote ones do not. The references in the parameters of all tools can add up to 4 MiB, and so can the grammar of a request. More references are an error when a function is strict, and a larger grammar always is.

## How an engine uses it

An engine asks `Rule::admitted` with a beginning of the reply before it draws the next token, and draws as if the others were not in the vocabulary. The questions can come in any order, so a pass that checks several guesses asks once for each of them. The grammar goes back to the part that two questions share.

The draw is exact. Each engine compares it in its tests with a full sort of the admitted tokens: [Qwen4](../apple-m5-pro/qwen4/compute/tests/output.rs) and [Qwen3.5](../apple-m5-pro/qwen3.5/compute/src/sample.rs).

## Tests

[The tests](tests/rule.rs) write random replies that a rule admits, read them back and compare them with the request.

```sh
cargo test -p lwie-grammar
```

[A script](../../scripts/held_output.py) asks a running service with a real model for formats and calls, at temperature 0 and 1, with reasoning and without, and checks every reply.
